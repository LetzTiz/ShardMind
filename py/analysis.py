DQ = chr(34)  # double-quote char (prevents smart-quote corruption on copy-paste)
import js
import sys

def update_loading(msg):
    # Update both loading screen and sidebar status
    try:
        el = js.document.getElementById('loading-packages')
        if el:
            el.textContent = msg
        el2 = js.document.getElementById('py-status-text')
        if el2:
            el2.textContent = msg
    except:
        pass
    print(f'[ShardMind] {msg}')

def set_py_ready():
    # Signal to JavaScript that Python engine is ready
    js.pyReady = True
    # Hide loading screen
    loading = js.document.getElementById('loading-screen')
    if loading:
        loading.classList.add('hidden')
    # Update sidebar status
    try:
        if js.window.setPyStatus:
            lang = js.window.currentLang or 'de'
            msg = '✓ Python-Engine bereit' if lang == 'de' else '✓ Python engine ready'
            js.window.setPyStatus('ready', msg)
    except:
        pass

def set_py_error(msg):
    # Signal to JavaScript that Python loading failed
    try:
        if js.window.setPyStatus:
            js.window.setPyStatus('error', msg)
    except:
        pass
    # Still hide loading screen so app is usable
    loading = js.document.getElementById('loading-screen')
    if loading:
        loading.classList.add('hidden')

# =============================================================================
# IMPORT PACKAGES WITH PROGRESS
# =============================================================================

try:
    update_loading('Loading NumPy...')
    import numpy as np
    
    update_loading('Loading OpenCV...')
    import cv2
    
    update_loading('Loading scikit-learn...')
    from sklearn.cluster import AgglomerativeClustering
    
    update_loading('Loading SciPy...')
    from scipy.spatial.distance import cdist
    
    update_loading('Loading Pillow...')
    from PIL import Image
    
    update_loading('Loading utilities...')
    from pyodide.ffi import to_js, create_proxy
    import json
    import base64
    from io import BytesIO
    import uuid
    
    update_loading('Alle Pakete geladen ✓')

except Exception as e:
    error_msg = f'Import-Fehler: {str(e)[:100]}'
    print(f'[ShardMind ERROR] {error_msg}')
    update_loading(error_msg)
    set_py_error(error_msg)
    raise  # re-raise so we don't execute code that depends on these imports

# =============================================================================
# HELPER: Convert images between JS and Python
# =============================================================================

def uint8_to_cv2(uint8_array):
    # Convert JS Uint8Array to OpenCV image
    buf = bytes(uint8_array)
    nparr = np.frombuffer(buf, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def cv2_to_dataurl(img):
    # Convert OpenCV image to data URL
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = BytesIO()
    pil.save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'data:image/png;base64,{b64}'

def gen_id():
    return f'SM-{uuid.uuid4().hex[:8].upper()}'

# =============================================================================
# FRAGMENT DETECTION (full port from Streamlit version)
# =============================================================================

def separate_touching_fragments(mask, min_area=100, separation_strength=0.5):
    if mask is None or cv2.countNonZero(mask) == 0:
        return mask
    
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    threshold = 0.6 - (separation_strength * 0.4)
    _, sure_fg = cv2.threshold(dist_norm, threshold, 1.0, cv2.THRESH_BINARY)
    sure_fg = np.uint8(sure_fg * 255)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(mask, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(mask_color, markers)
    
    separated = np.zeros_like(mask)
    separated[markers > 1] = 255
    separated[markers == -1] = 0
    return separated


def segment_fragments(image, min_area=100, project='', mode='auto', separation_strength=0.5):
    try:
        return _segment_fragments_inner(image, min_area, project, mode, separation_strength)
    except Exception as e:
        print(f'[ShardMind] CRITICAL: segment_fragments failed: {str(e)[:150]}')
        try:
            js.window.toast(f'Segmentierung fehlgeschlagen: {str(e)[:60]}', 'error')
        except:
            pass
        return []

def _segment_fragments_inner(image, min_area=100, project='', mode='auto', separation_strength=0.5):
    h, w = image.shape[:2]
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2Lab)
    
    masks = []
    
    if mode in ['auto', 'light_bg', 'porcelain']:
        adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8)
        masks.append(adapt)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        masks.append(otsu)
        l_ch = lab[:, :, 0]
        _, lab_th = cv2.threshold(l_ch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        masks.append(lab_th)
    
    if mode in ['auto', 'dark_bg']:
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.append(inv)
    
    if mode in ['porcelain']:
        margin = 30
        corners = [
            gray[margin:2*margin, margin:2*margin],
            gray[margin:2*margin, w-2*margin:w-margin],
            gray[h-2*margin:h-margin, margin:2*margin],
            gray[h-2*margin:h-margin, w-2*margin:w-margin]
        ]
        bg_mean = np.mean([c.mean() for c in corners if c.size > 0])
        bg_std = np.mean([c.std() for c in corners if c.size > 0])
        
        shadow_thresh = bg_mean - 20 - bg_std
        shadow_mask = (gray < shadow_thresh).astype(np.uint8) * 255
        masks.append(shadow_mask)
        
        l_channel = lab[:, :, 0]
        l_thresh = np.percentile(l_channel, 15)
        l_mask = (l_channel < l_thresh).astype(np.uint8) * 255
        masks.append(l_mask)
        
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([90, 25, 40]), np.array([130, 255, 255]))
        green_mask = cv2.inRange(hsv, np.array([35, 25, 40]), np.array([85, 255, 255]))
        sat_mask = (hsv[:, :, 1] > 30).astype(np.uint8) * 255
        color_mask = cv2.bitwise_or(blue_mask, green_mask)
        color_mask = cv2.bitwise_or(color_mask, sat_mask)
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        color_expanded = cv2.dilate(color_mask, kernel_dilate, iterations=2)
        masks.append(color_expanded)
    
    if mode in ['auto', 'high_contrast']:
        edges = cv2.Canny(gray, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        edges = cv2.dilate(edges, kernel, iterations=3)
        contours_e, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge_mask = np.zeros_like(gray)
        cv2.drawContours(edge_mask, contours_e, -1, 255, -1)
        masks.append(edge_mask)
        
        corners_img = [image[0:30, 0:30], image[0:30, w-30:w], image[h-30:h, 0:30], image[h-30:h, w-30:w]]
        bg_colors = np.vstack([c.reshape(-1, 3) for c in corners_img if c.size > 0])
        bg_mean_c = np.mean(bg_colors, axis=0)
        bg_std_c = np.std(bg_colors, axis=0) + 15
        diff = np.abs(image.astype(float) - bg_mean_c)
        fg_mask = np.any(diff > bg_std_c * 2, axis=2).astype(np.uint8) * 255
        masks.append(fg_mask)
    
    if mode in ['aerial', 'field_survey']:
        # Aerial/survey mode: detect ceramic sherds on natural ground
        # Strategy: find color anomalies against earth background
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        # Sample background from image edges (natural ground)
        edge_w = max(20, w // 15)
        edge_h = max(20, h // 15)
        bg_samples = np.vstack([
            image[0:edge_h, :].reshape(-1, 3),
            image[-edge_h:, :].reshape(-1, 3),
            image[:, 0:edge_w].reshape(-1, 3),
            image[:, -edge_w:].reshape(-1, 3),
        ])
        bg_mean_lab = np.mean(cv2.cvtColor(bg_samples.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(float), axis=0)
        
        # Color distance from background in Lab space
        lab_img = cv2.cvtColor(image, cv2.COLOR_BGR2Lab).astype(float)
        color_dist = np.sqrt(np.sum((lab_img - bg_mean_lab) ** 2, axis=2))
        
        # Threshold: pixels significantly different from background
        dist_thresh = np.percentile(color_dist, 85)  # top 15% most different
        anomaly_mask = (color_dist > dist_thresh).astype(np.uint8) * 255
        masks.append(anomaly_mask)
        
        # Ceramic tends to be warmer (reddish-brown-orange) than soil
        # Detect warm-colored regions: H < 25 (red/orange/brown) with some saturation
        warm_mask = cv2.inRange(hsv, np.array([0, 20, 50]), np.array([25, 255, 220]))
        masks.append(warm_mask)
        
        # Also detect very bright anomalies (white/light sherds on dark earth)
        v_ch = hsv[:, :, 2]
        v_median = np.median(v_ch)
        bright_mask = ((v_ch > v_median + 40) & (v_ch > 120)).astype(np.uint8) * 255
        masks.append(bright_mask)
        
        # Edge-based detection for texture anomalies
        edges_a = cv2.Canny(gray, 40, 120)
        kernel_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges_a = cv2.dilate(edges_a, kernel_a, iterations=2)
        # Only keep edges that overlap with color anomalies
        edge_anomaly = cv2.bitwise_and(edges_a, anomaly_mask)
        kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        edge_anomaly = cv2.dilate(edge_anomaly, kernel_fill, iterations=3)
        masks.append(edge_anomaly)
        
        if mode == 'field_survey':
            # Field survey: also use texture/LBP-like features
            # Detect smooth regions (ceramic) vs rough (soil/gravel)
            local_std = cv2.blur((gray.astype(float) - cv2.blur(gray.astype(float), (11,11)))**2, (11,11))
            smooth_mask = (local_std < np.percentile(local_std, 30)).astype(np.uint8) * 255
            # Combine: smooth + color anomaly = likely sherd
            smooth_anomaly = cv2.bitwise_and(smooth_mask, anomaly_mask)
            kernel_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            smooth_anomaly = cv2.dilate(smooth_anomaly, kernel_sm, iterations=2)
            masks.append(smooth_anomaly)
    
    combined = np.zeros_like(gray)
    for m in masks:
        combined = cv2.bitwise_or(combined, m)
    
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open, iterations=1)
    cleaned = separate_touching_fragments(cleaned, min_area, separation_strength)
    
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_clean, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_clean, iterations=1)
    
    border = 5
    cleaned[:border, :] = 0
    cleaned[-border:, :] = 0
    cleaned[:, :border] = 0
    cleaned[:, -border:] = 0
    
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    pieces = []
    max_area = h * w * 0.6
    
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / (bh + 1e-6)
        if aspect < 0.12 or aspect > 8:
            continue
        
        # Filter scale bars: very elongated objects with high contrast (black/white pattern)
        if aspect > 3.5 or (1/aspect) > 3.5:
            # Check if this looks like a scale bar (high black/white contrast pattern)
            roi_check = gray[y:y+bh, x:x+bw]
            if roi_check.size > 0:
                roi_std = np.std(roi_check)
                roi_mean = np.mean(roi_check)
                # Scale bars have very high stddev (alternating black/white)
                if roi_std > 60:
                    print(f'[ShardMind] Filtered scale bar: aspect={aspect:.1f}, std={roi_std:.0f}')
                    continue
        
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
            if solidity < 0.25:  # lower threshold for triangular pieces
                continue
        
        mg = 10
        x1, y1 = max(0, x - mg), max(0, y - mg)
        x2, y2 = min(w, x + bw + mg), min(h, y + bh + mg)
        
        roi = image[y1:y2, x1:x2].copy()
        piece_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(piece_mask, [c], -1, 255, -1)
        mask_roi = piece_mask[y1:y2, x1:x2].copy()
        
        contour_rel = c.copy()
        contour_rel[:, :, 0] -= x1
        contour_rel[:, :, 1] -= y1
        
        M = cv2.moments(c)
        cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else x + bw // 2
        cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else y + bh // 2
        
        # Auto-classify - use DOMINANT color from STRONGLY saturated pixels
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Separate saturated (colored) vs unsaturated (ceramic body) pixels
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        
        # Use strong saturation to isolate clearly colored pixels
        strong_colored = (s_ch > 70) & (mask_roi > 0)
        medium_colored = (s_ch > 35) & (mask_roi > 0)
        total_masked = np.sum(mask_roi > 0)
        strong_ratio = np.sum(strong_colored) / max(total_masked, 1)
        medium_ratio = np.sum(medium_colored) / max(total_masked, 1)
        
        if np.sum(strong_colored) > 30:
            # Use histogram peak for robust hue detection (not mean/median)
            hue_vals = h_ch[strong_colored]
            hist, bin_edges = np.histogram(hue_vals, bins=36, range=(0, 180))
            peak_bin = np.argmax(hist)
            h_val = float(bin_edges[peak_bin] + 2.5)  # center of 5-degree bin
            s_val = float(np.mean(s_ch[strong_colored]))
            v_val = float(np.mean(v_ch[strong_colored]))
        elif np.sum(medium_colored) > 30:
            hue_vals = h_ch[medium_colored]
            hist, bin_edges = np.histogram(hue_vals, bins=36, range=(0, 180))
            peak_bin = np.argmax(hist)
            h_val = float(bin_edges[peak_bin] + 2.5)
            s_val = float(np.mean(s_ch[medium_colored]))
            v_val = float(np.mean(v_ch[medium_colored]))
        else:
            mean_hsv = cv2.mean(hsv, mask=mask_roi)
            h_val, s_val, v_val = mean_hsv[:3]
        
        # OpenCV HSV: H=0-180, S=0-255, V=0-255
        # Corrected hue ranges with no gaps:
        # Red=0-8 or 170-180, Orange=8-18, Brown=18-30,
        # Yellow=30-38, Green=38-75, Blue=75-135, Violet=135-170
        if s_val < 25:
            color_name = 'Weiß' if v_val > 180 else ('Grau' if v_val > 100 else 'Schwarz')
        elif h_val < 8 or h_val > 170: color_name = 'Rot'
        elif h_val < 18: color_name = 'Orange'
        elif h_val < 30: color_name = 'Braun'
        elif h_val < 38: color_name = 'Gelb'
        elif h_val < 75: color_name = 'Grün'
        elif h_val < 135: color_name = 'Blau'
        else: color_name = 'Violett'
        
        # Approximate Munsell notation from HSV
        # Munsell: Hue Value/Chroma (e.g. 7.5YR 5/4)
        munsell = ''
        m_value = round(v_val / 255 * 9 + 1)  # Munsell Value 1-10
        m_chroma = round(s_val / 255 * 8)      # Munsell Chroma 0-8
        if s_val < 25:
            munsell = f'N {m_value}/' # Neutral
        elif h_val < 8 or h_val > 170:
            munsell = f'5R {m_value}/{m_chroma}'
        elif h_val < 13:
            munsell = f'5YR {m_value}/{m_chroma}'
        elif h_val < 18:
            munsell = f'7.5YR {m_value}/{m_chroma}'
        elif h_val < 25:
            munsell = f'10YR {m_value}/{m_chroma}'
        elif h_val < 32:
            munsell = f'2.5Y {m_value}/{m_chroma}'
        elif h_val < 38:
            munsell = f'5Y {m_value}/{m_chroma}'
        elif h_val < 55:
            munsell = f'5GY {m_value}/{m_chroma}'
        elif h_val < 75:
            munsell = f'5G {m_value}/{m_chroma}'
        elif h_val < 100:
            munsell = f'5BG {m_value}/{m_chroma}'
        elif h_val < 135:
            munsell = f'5B {m_value}/{m_chroma}'
        elif h_val < 155:
            munsell = f'5PB {m_value}/{m_chroma}'
        else:
            munsell = f'5P {m_value}/{m_chroma}'
        
        if s_val < 20 and v_val > 200: material = 'Porzellan'
        elif 10 < h_val < 30 and s_val > 30: material = 'Keramik'
        elif s_val < 25 and v_val < 100: material = 'Metall'
        else: material = 'Keramik'
        
        name = f'{material}_{color_name}'
        
        # ---- Decoration analysis ----
        # Decoration = VARIED/PATTERNED painted areas
        # NOT: uniform solid color areas (like a solid blue wedge)
        colored_frac = medium_ratio
        
        has_decoration = False
        if colored_frac > 0.03 and total_masked > 100:
            if np.sum(medium_colored) > 20:
                h_colored = h_ch[medium_colored]
                s_colored = s_ch[medium_colored]
                h_std = float(np.std(h_colored))
                s_std = float(np.std(s_colored))
                
                # Count distinct color clusters using hue histogram
                hue_hist, _ = np.histogram(h_colored, bins=18, range=(0, 180))
                significant_bins = np.sum(hue_hist > (len(h_colored) * 0.05))  # bins with >5% of pixels
                
                # SOLID COLOR = single dominant hue (1-2 bins), low hue variation
                is_solid_color = (h_std < 15 and significant_bins <= 2)
                
                if is_solid_color:
                    # Uniform solid color = body color/glaze, NOT decoration
                    # Exception: if there are multiple SEPARATE colored regions (e.g. bands + dots)
                    has_decoration = False
                elif colored_frac > 0.10 and (h_std > 12 or significant_bins > 2):
                    # Varied colors or multiple color clusters = decoration
                    has_decoration = True
                elif colored_frac > 0.15 and colored_frac < 0.65 and not is_solid_color:
                    # Mixed colored/uncolored with some variation = painted decoration
                    has_decoration = True
        
        # Curvature
        pts = c.reshape(-1, 2).astype(float)
        n_pts = len(pts)
        curvatures = []
        step = max(1, n_pts // 20)
        for ii in range(0, n_pts, step):
            p_prev = pts[(ii - step) % n_pts]
            p_curr = pts[ii]
            p_next = pts[(ii + step) % n_pts]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
            l1 = np.linalg.norm(v1)
            l2 = np.linalg.norm(v2)
            if l1 > 0 and l2 > 0:
                curvatures.append(cross / (l1 * l2 * (l1 + l2) / 2 + 1e-9))
        curvature = float(np.median(curvatures)) if curvatures else 0.0
        
        # Thumbnail as data URL (resize large thumbnails to save memory)
        thumb_h, thumb_w = roi.shape[:2]
        MAX_THUMB = 400
        if max(thumb_h, thumb_w) > MAX_THUMB:
            thumb_scale = MAX_THUMB / max(thumb_h, thumb_w)
            thumb_roi = cv2.resize(roi, (int(thumb_w * thumb_scale), int(thumb_h * thumb_scale)), interpolation=cv2.INTER_AREA)
        else:
            thumb_roi = roi
        thumb_url = cv2_to_dataurl(thumb_roi)
        
        # Features for clustering
        lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab)
        lab_mean, lab_std = cv2.meanStdDev(lab_roi, mask=mask_roi)
        color_feat = np.concatenate([lab_mean.flatten(), lab_std.flatten()])
        
        hull_c = cv2.convexHull(contour_rel)
        hull_area_c = cv2.contourArea(hull_c)
        solidity_f = area / (hull_area_c + 1) if hull_area_c > 0 else 0
        perimeter = cv2.arcLength(contour_rel, True)
        circularity_f = 4 * np.pi * area / (perimeter ** 2 + 1)
        
        piece_data = {
            'id': gen_id(),
            'name': name,
            'material': material,
            'color_name': color_name,
            'munsell': munsell,
            'area': float(area),
            'centroid': [int(cx), int(cy)],
            'bbox': [int(x), int(y), int(bw), int(bh)],
            'excavation': project,
            'has_decoration': bool(has_decoration),
            'curvature': curvature,
            'is_edge_piece': has_decoration or curvature > 0.005,
            'thumbnailDataUrl': thumb_url,
            'color_features': color_feat.tolist(),
            'solidity': float(solidity_f),
            'circularity': float(circularity_f),
            # Store contour and offset for reconstruction
            'contour_global': c.tolist(),
            'offset': [int(x1), int(y1)],
            'thumbnail_shape': [int(roi.shape[0]), int(roi.shape[1])],
        }
        
        pieces.append(piece_data)
    
    return pieces


# =============================================================================
# CLUSTERING
# =============================================================================

def calc_similarity(p1, p2):
    score = 0
    
    c1 = np.array(p1.get('color_features', []))
    c2 = np.array(p2.get('color_features', []))
    if len(c1) > 0 and len(c2) > 0:
        dist = np.linalg.norm(c1 - c2)
        score += max(0, 100 - dist * 2) * 0.4
    
    if p1.get('material') == p2.get('material'):
        score += 30
    
    a1, a2 = p1.get('area', 0), p2.get('area', 0)
    if a1 > 0 and a2 > 0:
        ratio = min(a1, a2) / max(a1, a2)
        score += ratio * 20
    
    sol_diff = abs(p1.get('solidity', 0) - p2.get('solidity', 0))
    score += max(0, 10 - sol_diff * 20)
    
    return score


def cluster_pieces(pieces, threshold=35):
    n = len(pieces)
    if n < 2:
        return [0] if n == 1 else []
    
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s = calc_similarity(pieces[i], pieces[j])
            sim[i, j] = sim[j, i] = s
    
    dist = 100 - sim
    np.fill_diagonal(dist, 0)
    
    try:
        cl = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=100 - threshold,
            metric='precomputed',
            linkage='average'
        )
        labels = cl.fit_predict(dist)
        return labels.tolist()
    except:
        return [0] * n


# =============================================================================
# RECONSTRUCTION (Circle-fitting)
# =============================================================================

def reconstruct_group(pieces_data, canvas_size=800):
    # Reconstruct using circle fitting — places fragments using centroids and contour masks
    n = len(pieces_data)
    canvas = np.ones((canvas_size, canvas_size, 3), dtype=np.uint8) * 240
    canvas_center = canvas_size // 2
    target_radius = canvas_size * 0.42
    
    # Decode all piece images first
    piece_images = []
    piece_masks = []
    for p in pieces_data:
        data_url = p.get('thumbnailDataUrl', '')
        if not data_url or len(data_url) < 50:
            piece_images.append(None)
            piece_masks.append(None)
            continue
        try:
            b64_data = data_url.split(',')[1]
            img_bytes = base64.b64decode(b64_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            thumb = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)  # UNCHANGED to get alpha if present
            if thumb is None:
                piece_images.append(None)
                piece_masks.append(None)
                continue
            
            # Handle RGBA (use alpha as mask)
            if thumb.shape[2] == 4:
                alpha = thumb[:, :, 3]
                bgr = thumb[:, :, :3]
                piece_images.append(bgr)
                piece_masks.append(alpha)
            else:
                piece_images.append(thumb)
                # Create mask from non-white pixels (multi-channel check)
                gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
                # Use both brightness AND color difference from white
                b, g, r = cv2.split(thumb)
                not_white = (gray < 235) | (np.abs(b.astype(int) - g.astype(int)) > 10) | (np.abs(b.astype(int) - r.astype(int)) > 10)
                mask = (not_white.astype(np.uint8)) * 255
                # Clean up mask
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
                piece_masks.append(mask)
        except:
            piece_images.append(None)
            piece_masks.append(None)
    
    # Get all centroids for positioning
    centroids = []
    valid_indices = []
    for idx, p in enumerate(pieces_data):
        if piece_images[idx] is None:
            continue
        centroid = p.get('centroid')
        if centroid and len(centroid) == 2:
            centroids.append(centroid)
            valid_indices.append(idx)
    
    if len(centroids) == 0:
        return canvas
    
    centroids = np.array(centroids, dtype=float)
    
    # Circle fitting from centroids (more robust than blue-pixel detection)
    # All fragments of a plate should have centroids on a circle
    if len(centroids) >= 3:
        x_arr = centroids[:, 0]
        y_arr = centroids[:, 1]
        A = np.column_stack([x_arr, y_arr, np.ones_like(x_arr)])
        b_arr = x_arr**2 + y_arr**2
        try:
            result, _, _, _ = np.linalg.lstsq(A, b_arr, rcond=None)
            plate_cx = result[0] / 2
            plate_cy = result[1] / 2
            plate_r = np.sqrt(max(0, result[2] + plate_cx**2 + plate_cy**2))
            if plate_r < 20:
                raise ValueError('too small')
        except:
            plate_cx = float(np.mean(x_arr))
            plate_cy = float(np.mean(y_arr))
            dists = np.sqrt((x_arr - plate_cx)**2 + (y_arr - plate_cy)**2)
            plate_r = float(max(100, np.max(dists) * 1.4))
    else:
        plate_cx = float(np.mean(centroids[:, 0]))
        plate_cy = float(np.mean(centroids[:, 1]))
        plate_r = 200.0
    
    # Also try blue-pixel circle fitting for better accuracy
    all_blue_pts = []
    for idx in valid_indices:
        p = pieces_data[idx]
        thumb = piece_images[idx]
        offset = p.get('offset', [0, 0])
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        # Blue pixels: H=75-135, S>50
        blue_mask = (hsv[:, :, 0] > 75) & (hsv[:, :, 0] < 135) & (hsv[:, :, 1] > 50)
        if piece_masks[idx] is not None:
            blue_mask = blue_mask & (piece_masks[idx] > 128)
        local_pts = np.column_stack(np.where(blue_mask))[:, ::-1]  # x, y
        if len(local_pts) > 10:
            step = max(1, len(local_pts) // 300)
            global_pts = local_pts[::step] + np.array([offset[0], offset[1]])
            all_blue_pts.extend(global_pts.tolist())
    
    if len(all_blue_pts) > 50:
        bp = np.array(all_blue_pts, dtype=float)
        A2 = np.column_stack([bp[:, 0], bp[:, 1], np.ones(len(bp))])
        b2 = bp[:, 0]**2 + bp[:, 1]**2
        try:
            res2, _, _, _ = np.linalg.lstsq(A2, b2, rcond=None)
            bcx = res2[0] / 2
            bcy = res2[1] / 2
            br = np.sqrt(max(0, res2[2] + bcx**2 + bcy**2))
            if br > 30:
                plate_cx, plate_cy, plate_r = float(bcx), float(bcy), float(br)
        except:
            pass
    
    scale = float(target_radius / max(plate_r, 1))
    scale = float(np.clip(scale, 0.1, 4.0))
    
    # Place each fragment
    for idx in valid_indices:
        p = pieces_data[idx]
        thumb = piece_images[idx]
        mask = piece_masks[idx]
        if thumb is None:
            continue
        
        offset = p.get('offset', [0, 0])
        centroid = p.get('centroid', [offset[0] + thumb.shape[1]//2, offset[1] + thumb.shape[0]//2])
        h_t, w_t = thumb.shape[:2]
        
        nw = max(1, int(w_t * scale))
        nh = max(1, int(h_t * scale))
        thumb_s = cv2.resize(thumb, (nw, nh), interpolation=cv2.INTER_AREA)
        
        # Scale mask
        if mask is not None:
            mask_s = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            gray_t = cv2.cvtColor(thumb_s, cv2.COLOR_BGR2GRAY)
            _, mask_s = cv2.threshold(gray_t, 235, 255, cv2.THRESH_BINARY_INV)
        
        # Use contour mask if available (most accurate)
        contour_data = p.get('contour_global')
        if contour_data and len(contour_data) > 4:
            try:
                contour_arr = np.array(contour_data).reshape(-1, 1, 2).astype(float)
                local_contour = contour_arr.copy()
                local_contour[:, :, 0] = (local_contour[:, :, 0] - offset[0]) * scale
                local_contour[:, :, 1] = (local_contour[:, :, 1] - offset[1]) * scale
                local_contour = local_contour.astype(np.int32)
                contour_mask = np.zeros((nh, nw), dtype=np.uint8)
                cv2.drawContours(contour_mask, [local_contour], -1, 255, -1)
                if np.sum(contour_mask > 0) > 50:
                    mask_s = contour_mask
            except:
                pass
        
        # Fragment centroid in local thumbnail coords
        local_cx = (centroid[0] - offset[0]) * scale
        local_cy = (centroid[1] - offset[1]) * scale
        
        # Where the centroid maps to on canvas
        canvas_cx = canvas_center + (centroid[0] - plate_cx) * scale
        canvas_cy = canvas_center + (centroid[1] - plate_cy) * scale
        
        # Top-left of fragment on canvas
        px = int(canvas_cx - local_cx)
        py_pos = int(canvas_cy - local_cy)
        
        # Clip to canvas bounds
        dx1 = max(0, px)
        dy1 = max(0, py_pos)
        dx2 = min(canvas_size, px + nw)
        dy2 = min(canvas_size, py_pos + nh)
        sx1 = dx1 - px
        sy1 = dy1 - py_pos
        
        if dx2 > dx1 and dy2 > dy1:
            t_h, t_w = dy2 - dy1, dx2 - dx1
            if sy1 + t_h <= thumb_s.shape[0] and sx1 + t_w <= thumb_s.shape[1]:
                roi = canvas[dy1:dy2, dx1:dx2]
                t_roi = thumb_s[sy1:sy1 + t_h, sx1:sx1 + t_w]
                m_roi = mask_s[sy1:sy1 + t_h, sx1:sx1 + t_w]
                
                if roi.shape[:2] == t_roi.shape[:2]:
                    alpha = cv2.cvtColor(m_roi, cv2.COLOR_GRAY2BGR).astype(float) / 255
                    blended = t_roi.astype(float) * alpha + roi.astype(float) * (1 - alpha)
                    canvas[dy1:dy2, dx1:dx2] = blended.astype(np.uint8)
    
    # Draw plate circle guide
    cv2.circle(canvas, (canvas_center, canvas_center), int(target_radius), (200, 195, 190), 2, cv2.LINE_AA)
    cv2.circle(canvas, (canvas_center, canvas_center), 3, (180, 175, 170), -1)
    
    return canvas


# =============================================================================
# EDGE MATCHING (for match display)
# =============================================================================

def extract_edge_signature(contour_list, num_points=64):
    contour = np.array(contour_list).reshape(-1, 2).astype(float)
    if len(contour) < 5:
        return None
    
    diffs = np.diff(contour, axis=0)
    lengths = np.sqrt((diffs ** 2).sum(axis=1))
    cumlen = np.concatenate([[0], np.cumsum(lengths)])
    total_len = cumlen[-1]
    
    if total_len < 1:
        return None
    
    target_lens = np.linspace(0, total_len, num_points)
    resampled = np.zeros((num_points, 2))
    
    for i, target in enumerate(target_lens):
        idx = np.searchsorted(cumlen, target)
        idx = min(idx, len(cumlen) - 1)
        if idx == 0:
            resampled[i] = contour[0]
        else:
            t = (target - cumlen[idx - 1]) / (cumlen[idx] - cumlen[idx - 1] + 1e-6)
            resampled[i] = contour[idx - 1] + t * (contour[idx] - contour[idx - 1])
    
    curvature = np.zeros(num_points)
    for i in range(num_points):
        p_prev = resampled[(i - 2) % num_points]
        p_curr = resampled[i]
        p_next = resampled[(i + 2) % num_points]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        curvature[i] = np.arctan2(cross, dot + 1e-6)
    
    return curvature


def find_edge_matches(pieces_data, min_match_score=0.3):
    n = len(pieces_data)
    matches = []
    
    sigs = []
    for p in pieces_data:
        contour = p.get('contour_global')
        if contour:
            sig = extract_edge_signature(contour)
        else:
            sig = None
        sigs.append(sig)
    
    for i in range(n):
        if sigs[i] is None:
            continue
        for j in range(i + 1, n):
            if sigs[j] is None:
                continue
            
            best_score = 0
            best_rotation = 0
            curv_i = sigs[i]
            curv_j = sigs[j]
            num_pts = len(curv_i)
            
            for rot in range(0, num_pts, num_pts // 8):
                curv_j_rot = np.roll(-curv_j[::-1], rot)
                correlation = np.correlate(curv_i, curv_j_rot, mode='same')
                max_corr = np.max(correlation)
                if max_corr > best_score:
                    best_score = max_corr
                    best_rotation = rot
            
            score = best_score / (num_pts * np.pi)
            
            c1 = np.array(pieces_data[i].get('color_features', []))
            c2 = np.array(pieces_data[j].get('color_features', []))
            if len(c1) > 0 and len(c2) > 0:
                color_dist = np.linalg.norm(c1 - c2)
                score += max(0, 0.3 - color_dist / 500)
            
            if score > min_match_score:
                matches.append({
                    'piece_i': i,
                    'piece_j': j,
                    'score': score * 100,
                    'rotation': best_rotation * 360 / num_pts
                })
    
    matches.sort(key=lambda x: x['score'], reverse=True)
    return matches


# =============================================================================
# EXPOSED FUNCTIONS (called from JavaScript)
# =============================================================================

def py_analyze(uint8_data, min_area, mode, separation, project):
    # Main analysis function called from JS
    try:
        # Convert Uint8Array to numpy
        buf = bytes(uint8_data)
        nparr = np.frombuffer(buf, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            print('[ShardMind] ERROR: Could not decode image')
            return to_js([])
        
        # CRITICAL: Resize large images to prevent WASM memory crash
        h, w = img.shape[:2]
        MAX_DIM = 2000  # Max dimension in pixels
        if max(h, w) > MAX_DIM:
            scale = MAX_DIM / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f'[ShardMind] Resized {w}x{h} → {new_w}x{new_h} to prevent memory issues')
        
        # Ensure min_area is reasonable relative to image size
        img_area = img.shape[0] * img.shape[1]
        if min_area < 50:
            min_area = 50
        
        pieces = segment_fragments(img, min_area, project, mode, separation)
        return to_js(pieces, dict_converter=js.Object.fromEntries)
    except Exception as e:
        error_msg = str(e)[:200]
        print(f'[ShardMind] Analysis error: {error_msg}')
        # Signal error to JS
        try:
            js.window.toast(f'Analyse-Fehler: {error_msg[:80]}', 'error')
        except:
            pass
        return to_js([])

def py_cluster(pieces_json, threshold):
    # Clustering function called from JS
    pieces = pieces_json.to_py()
    labels = cluster_pieces(pieces, threshold)
    return to_js(labels)

def py_reconstruct(pieces_json, canvas_size):
    # Reconstruction function called from JS
    pieces = pieces_json.to_py()
    
    canvas = reconstruct_group(pieces, canvas_size)
    
    if canvas is None:
        return to_js({'imageDataUrl': None, 'matches': []})
    
    data_url = cv2_to_dataurl(canvas)
    
    # Edge matches
    matches = find_edge_matches(pieces)
    
    return to_js({
        'imageDataUrl': data_url,
        'matches': matches[:10]
    }, dict_converter=js.Object.fromEntries)



# =============================================================================
# DECORATION → LINE DRAWING EXTRACTION
# =============================================================================

def extract_decoration_lineart(data_url, line_thickness=2, detail_level=50, edge_sensitivity=50, deco_type='auto'):
    # Extract decoration from a fragment photo and create a scaled line drawing.
    # Process:
    # 1. Isolate decorated areas (colored regions) from the ceramic body
    # 2. Apply adaptive edge detection tuned by deco_type
    # 3. Clean and vectorize edges into line art
    # 4. Generate SVG with proper scale
    # Decode image from data URL
    try:
        b64_data = data_url.split(',')[1]
        img_bytes = base64.b64decode(b64_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except:
        return None
    
    if img is None:
        return None
    
    h, w = img.shape[:2]
    
    # ---- Step 1: Create decoration mask ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect colored decoration (saturated regions)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    h_ch = hsv[:, :, 0]
    
    # Decoration types affect processing
    if deco_type == 'painted' or deco_type == 'auto':
        # Painted: look for saturated color areas
        color_mask = (s_ch > 25).astype(np.uint8) * 255
        
        # Also check for strong luminance variation
        l_ch = lab[:, :, 0]
        l_mean = np.mean(l_ch)
        l_mask = (np.abs(l_ch.astype(float) - l_mean) > 20).astype(np.uint8) * 255
        deco_mask = cv2.bitwise_or(color_mask, l_mask)
        
    elif deco_type == 'incised':
        # Incised: look for shadow lines (dark narrow features)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        _, deco_mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
    elif deco_type == 'stamped':
        # Stamped/relief: look for local height variation via shadow
        blur_large = cv2.GaussianBlur(gray, (31, 31), 0)
        local_diff = cv2.absdiff(gray, blur_large)
        _, deco_mask = cv2.threshold(local_diff, 15, 255, cv2.THRESH_BINARY)
        
    elif deco_type == 'band':
        # Band decoration: horizontal/circular patterns
        blue_mask = cv2.inRange(hsv, np.array([90, 25, 40]), np.array([130, 255, 255]))
        color_general = (s_ch > 30).astype(np.uint8) * 255
        deco_mask = cv2.bitwise_or(blue_mask, color_general)
        
    elif deco_type == 'figural':
        # Figural: strong contrast features
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        color_mask = (s_ch > 20).astype(np.uint8) * 255
        _, lum_mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        deco_mask = cv2.bitwise_or(color_mask, lum_mask)
        
    elif deco_type == 'ornamental':
        # Ornamental/geometric: regular patterns
        color_mask = (s_ch > 25).astype(np.uint8) * 255
        edges = cv2.Canny(gray, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        deco_mask = cv2.bitwise_or(color_mask, edges)
    else:
        deco_mask = (s_ch > 25).astype(np.uint8) * 255
    
    # Clean decoration mask
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    deco_mask = cv2.morphologyEx(deco_mask, cv2.MORPH_CLOSE, kernel_small, iterations=2)
    deco_mask = cv2.morphologyEx(deco_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
    
    # ---- Step 2: Edge detection on decoration ----
    # Map sensitivity (10-100) to Canny thresholds
    canny_low = max(10, 120 - edge_sensitivity)
    canny_high = max(30, 200 - edge_sensitivity)
    
    # Multi-scale edge detection
    edges1 = cv2.Canny(gray, canny_low, canny_high)
    
    # Apply CLAHE for enhanced local contrast edges
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    edges2 = cv2.Canny(enhanced, canny_low, canny_high)
    
    # Color channel edges
    b_ch, g_ch, r_ch = cv2.split(img)
    edges_b = cv2.Canny(b_ch, canny_low + 10, canny_high + 10)
    edges_g = cv2.Canny(g_ch, canny_low + 10, canny_high + 10)
    edges_r = cv2.Canny(r_ch, canny_low + 10, canny_high + 10)
    
    # Combine all edges
    all_edges = cv2.bitwise_or(edges1, edges2)
    all_edges = cv2.bitwise_or(all_edges, edges_b)
    all_edges = cv2.bitwise_or(all_edges, edges_g)
    all_edges = cv2.bitwise_or(all_edges, edges_r)
    
    # Focus on decoration area
    deco_edges = cv2.bitwise_and(all_edges, deco_mask)
    
    # Also keep strong edges in non-decoration areas (outlines)
    strong_edges = cv2.Canny(gray, canny_high, canny_high + 50)
    combined_edges = cv2.bitwise_or(deco_edges, strong_edges)
    
    # ---- Step 3: Clean and refine ----
    # Detail level controls morphological cleanup
    if detail_level < 30:
        # Less detail = more cleanup
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, k, iterations=2)
        combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_OPEN, k, iterations=1)
    elif detail_level > 70:
        # More detail = minimal cleanup
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, k, iterations=1)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, k, iterations=1)
    
    # Remove very small components (noise)
    contours, _ = cv2.findContours(combined_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_contour_area = max(5, (100 - detail_level) * 2)
    clean_edges = np.zeros_like(combined_edges)
    for c in contours:
        if cv2.contourArea(c) > min_contour_area or cv2.arcLength(c, False) > min_contour_area * 0.5:
            cv2.drawContours(clean_edges, [c], -1, 255, 1)
    
    # ---- Step 4: Create line drawing ----
    # White background, black lines
    lineart = np.ones((h, w, 3), dtype=np.uint8) * 250  # Slightly off-white like paper
    
    # Draw edges with specified thickness
    contours_final, _ = cv2.findContours(clean_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)
    
    for c in contours_final:
        # Approximate contour for smoother lines
        epsilon = max(0.5, (100 - detail_level) / 100.0 * 3.0)
        approx = cv2.approxPolyDP(c, epsilon, False)
        cv2.polylines(lineart, [approx], False, (30, 30, 30), line_thickness, cv2.LINE_AA)
    
    # Add fragment outline
    # Find the overall piece boundary
    piece_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, piece_mask = cv2.threshold(piece_gray, 240, 255, cv2.THRESH_BINARY_INV)
    piece_contours, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if piece_contours:
        largest = max(piece_contours, key=cv2.contourArea)
        cv2.drawContours(lineart, [largest], -1, (60, 60, 60), max(1, line_thickness), cv2.LINE_AA)
    
    # ---- Step 5: Generate SVG ----
    svg_paths = []
    for c in contours_final:
        epsilon = max(0.5, (100 - detail_level) / 100.0 * 3.0)
        approx = cv2.approxPolyDP(c, epsilon, False)
        if len(approx) >= 2:
            pts = approx.reshape(-1, 2)
            path_d = f'M {pts[0][0]},{pts[0][1]}'
            for pt in pts[1:]:
                path_d += f' L {pt[0]},{pt[1]}'
            svg_paths.append(path_d)
    
    # Add piece outline to SVG
    if piece_contours:
        largest = max(piece_contours, key=cv2.contourArea)
        outline_approx = cv2.approxPolyDP(largest, 2.0, True)
        if len(outline_approx) >= 3:
            pts = outline_approx.reshape(-1, 2)
            path_d = f'M {pts[0][0]},{pts[0][1]}'
            for pt in pts[1:]:
                path_d += f' L {pt[0]},{pt[1]}'
            path_d += ' Z'
            svg_paths.insert(0, path_d)  # Outline first
    
    svg_content = f'''<?xml version={DQ}1.0{DQ} encoding={DQ}UTF-8{DQ}?>
<svg xmlns={DQ}http://www.w3.org/2000/svg{DQ} 
     viewBox={DQ}0 0 {w} {h}{DQ} 
     width={DQ}{w}{DQ} height={DQ}{h}{DQ}>
  <title>ShardMind Decoration Line Drawing</title>
  <desc>Automatically extracted decoration from archaeological fragment</desc>
  <style>
    .outline {{ fill: none; stroke: #3c3c3c; stroke-width: {max(1, line_thickness)}; stroke-linecap: round; stroke-linejoin: round; }}
    .decoration {{ fill: none; stroke: #1e1e1e; stroke-width: {line_thickness}; stroke-linecap: round; stroke-linejoin: round; }}
  </style>
  <rect width={DQ}{w}{DQ} height={DQ}{h}{DQ} fill={DQ}#faf8f5{DQ}/>
'''
    
    if svg_paths:
        svg_content += f'  <path class={DQ}outline{DQ} d={DQ}{svg_paths[0]}{DQ}/>\n'
        for path_d in svg_paths[1:]:
            svg_content += f'  <path class={DQ}decoration{DQ} d={DQ}{path_d}{DQ}/>\n'
    
    svg_content += '</svg>'
    
    # ---- Dimensions estimate ----
    # Rough estimate: typical pottery shard is 3-15cm
    # Use area to estimate scale
    piece_area_px = 0
    if piece_contours:
        piece_area_px = cv2.contourArea(max(piece_contours, key=cv2.contourArea))
    
    # Estimate pixels per mm (rough heuristic)
    estimated_size_mm = 60  # assume ~60mm for a typical shard
    if piece_contours:
        x_, y_, bw_, bh_ = cv2.boundingRect(max(piece_contours, key=cv2.contourArea))
        max_dim = max(bw_, bh_)
        ppmm = max_dim / estimated_size_mm if estimated_size_mm > 0 else 1.0
    else:
        ppmm = max(w, h) / estimated_size_mm
    
    lineart_url = cv2_to_dataurl(lineart)
    
    return {
        'lineartDataUrl': lineart_url,
        'svgData': svg_content,
        'dimensions': {
            'width_px': int(w),
            'height_px': int(h),
            'width_mm': float(w / ppmm),
            'height_mm': float(h / ppmm),
            'ppmm': float(ppmm),
        }
    }


def py_extract_decoration(data_url, line_thickness, detail_level, edge_sensitivity, deco_type):
    # Called from JavaScript
    result = extract_decoration_lineart(
        str(data_url), 
        int(line_thickness), 
        int(detail_level), 
        int(edge_sensitivity), 
        str(deco_type)
    )
    
    if result is None:
        return to_js({'lineartDataUrl': None, 'svgData': None, 'dimensions': {}}, dict_converter=js.Object.fromEntries)
    
    return to_js(result, dict_converter=js.Object.fromEntries)



# =============================================================================
# FRAGMENT ASSEMBLY (put the fragments back together)
# =============================================================================
# Fragment assembly for ShardMind.
#
# Finds fragments whose break edges fit together and computes a rigid pose
# (rotation + translation) for each fragment so they can be drawn assembled.
#
# Pipeline
# 1. Per fragment: outer contour (resampled at a fixed step) and the surface
#    colour just inside the edge. All fragments are rescaled to a common
#    working size first.
# 2. Per pair, coarse search: every rotation in 5 degree steps; a correlation
#    finds the shifts where the edge of one fragment lies along the edge of
#    the other without overlapping it.
# 3. The best coarse poses are refined with a trimmed ICP on the contours,
#    pushed apart until they no longer overlap (worn edges leave a gap), and
#    scored: contact length, gap, overlap and colour continuity across the
#    seam, combined into a join probability.
# 4. Global assembly, best first: apply the join whose placement is best
#    supported by all contacts it creates and that overlaps nothing already
#    placed; merge groups; repeat.
#
# Only numpy, OpenCV and scipy are used, so it runs in the browser via Pyodide.
# No neural network: the only fitted part is a 6-weight logistic score.

from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Parameters (in working-scale pixels)
# ---------------------------------------------------------------------------
STEP = 2.5                 # contour sampling step
CANDIDATES_PER_PAIR = 12
CONTACT_DIST = 8.0         # max gap for two edge points to count as touching
MAX_OVERLAP = 0.04         # allowed overlap (fraction of smaller fragment)
COLOR_TAU = 14.0           # Lab distance scale for colour continuity
MIN_CONTACT = 30.0         # minimal contact length to accept a join (px)
WORK_SIZE = 150.0          # fragments are rescaled so the median sqrt(area) is this
# Join probability: logistic weights calibrated on synthetic broken vessels
# (ln contact, contact / perimeter, gap, colour continuity, overlap, ln coarse score).
# Fitted with a logistic regression on 10 synthetic cases (1622 candidates);
# leave-one-case-out AUC 0.94.
JOIN_WEIGHTS = (3.5, 1.3, -3.0, 4.4, -0.8, 2.2)
JOIN_BIAS = -26.7


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _resample_closed(pts, step):
    """Resample a closed polyline at (almost) uniform arc length."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.sqrt((np.diff(closed, axis=0) ** 2).sum(1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    n = max(16, int(round(total / step)))
    targets = np.linspace(0, total, n, endpoint=False)
    x = np.interp(targets, cum, closed[:, 0])
    y = np.interp(targets, cum, closed[:, 1])
    return np.stack([x, y], 1), total


def _smooth_closed(pts, sigma=1.2):
    if sigma <= 0:
        return pts
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(pts)
    for d in range(2):
        padded = np.concatenate([pts[-r:, d], pts[:, d], pts[:r, d]])
        out[:, d] = np.convolve(padded, k, mode='valid')
    return out


def _kabsch(src, dst):
    """Rigid 2D transform (R, t) minimising |R src + t - dst|."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    t = cd - R @ cs
    return R, t


def _to_h(R, t):
    T = np.eye(3)
    T[:2, :2] = R
    T[:2, 2] = t
    return T


def _apply(T, pts):
    return pts @ T[:2, :2].T + T[:2, 2]


# ---------------------------------------------------------------------------
# Fragment preparation
# ---------------------------------------------------------------------------
def prepare_all(items):
    """items: list of (img_bgr_crop, mask_crop, (origin_x, origin_y)) from one photo.

    Rescales everything to the working scale and prepares each fragment.
    Returns (fragments, scale); fragments that cannot be used are None.
    """
    areas = [float((m > 127).sum()) for _, m, _ in items]
    valid = [a for a in areas if a > 50]
    if not valid:
        return [None] * len(items), 1.0
    scale = WORK_SIZE / max(1.0, float(np.median(np.sqrt(valid))))
    out = []
    for img, m, (ox, oy) in items:
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        out.append(prepare_fragment(img, m, (ox * scale, oy * scale)))
    return out, scale


def join_probability(contact, perimeter, gap, color, overlap, coarse):
    w = JOIN_WEIGHTS
    z = (w[0] * np.log(max(contact, 1.0)) + w[1] * contact / max(perimeter, 1.0) + w[2] * gap
         + w[3] * color + w[4] * overlap + w[5] * np.log(max(coarse, 1.0)) + JOIN_BIAS)
    return float(1.0 / (1.0 + np.exp(-z)))


def prepare_fragment(img_bgr, mask, origin=(0, 0)):
    """img_bgr/mask: crop of the fragment. origin: crop position in the photo.

    Returns a dict with the contour in photo coordinates and everything the
    matcher needs, or None if the mask is unusable.
    """
    mask = (mask > 127).astype(np.uint8) * 255
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n_lab < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (lab == biggest).astype(np.uint8) * 255
    # crop tightly to the fragment (keeps the coarse search small)
    bx, by, bw, bh = (int(v) for v in stats[biggest, :4])
    x0, y0 = max(0, bx - 3), max(0, by - 3)
    x1, y1 = min(mask.shape[1], bx + bw + 3), min(mask.shape[0], by + bh + 3)
    mask = mask[y0:y1, x0:x1]
    img_bgr = img_bgr[y0:y1, x0:x1]
    origin = (origin[0] + x0, origin[1] + y0)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(c) < 20:
        return None
    # counter-clockwise in image coordinates (y down) => positive signed area
    area_signed = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if area_signed < 0:
        c = c[::-1]
    pts, perim = _resample_closed(c, STEP)
    pts = _smooth_closed(pts, 2.0)

    # Surface colour just inside the edge (Lab, blurred)
    lab_img = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    tang = np.roll(pts, -2, axis=0) - np.roll(pts, 2, axis=0)
    tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9)
    inward = np.stack([-tang[:, 1], tang[:, 0]], 1)  # left of the direction = inside for CCW (y down)
    inner = pts + inward * 4.0
    xi = np.clip(np.round(inner[:, 0]).astype(int), 0, mask.shape[1] - 1)
    yi = np.clip(np.round(inner[:, 1]).astype(int), 0, mask.shape[0] - 1)
    inside = mask[yi, xi] > 0
    if inside.mean() < 0.5:  # orientation guess was wrong: flip the normal
        inward = -inward
        inner = pts + inward * 4.0
        xi = np.clip(np.round(inner[:, 0]).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip(np.round(inner[:, 1]).astype(int), 0, mask.shape[0] - 1)
    colors = lab_img[yi, xi]

    ox, oy = origin
    return {
        'normals_in': inward,
        'pts': pts + np.array([ox, oy], float),  # photo coordinates
        'colors': colors,
        'perimeter': perim,
        'area': float((mask > 0).sum()),
        'mask': mask,
        'img': img_bgr,
        'origin': np.array([ox, oy], float),
    }


# ---------------------------------------------------------------------------
# Pairwise matching
# ---------------------------------------------------------------------------
ANGLE_STEP = 5            # degrees for the coarse rotation sweep
COARSE_SIZE = 40.0        # typical fragment size (sqrt of area) at the coarse scale
OVERLAP_WEIGHT = 2.5      # penalty per overlapping pixel in the coarse search


def set_coarse_scale(frags):
    """Pick one coarse scale for all fragments (same photo, same scale)."""
    med = float(np.median([np.sqrt(f['area']) for f in frags]))
    c = min(1.0, COARSE_SIZE / max(med, 1.0))
    for f in frags:
        f['coarse'] = c
        m = cv2.resize(f['mask'], None, fx=c, fy=c, interpolation=cv2.INTER_AREA)
        m = (m > 127).astype(np.uint8)
        f['c_mask'] = m
        k = np.ones((3, 3), np.uint8)
        f['c_band'] = (cv2.dilate(m, k, iterations=2) - m).astype(np.float32)
        f['c_core'] = cv2.erode(m, k, iterations=1).astype(np.float32)
        f['c_rot'] = None
    return c


def _rotations(f):
    """Rotated edge ring / core of a fragment at the coarse scale (cached)."""
    if f.get('c_rot') is not None:
        return f['c_rot']
    m = f['c_mask']
    h, w = m.shape
    D = int(np.ceil(np.hypot(h, w))) + 4
    k = np.ones((3, 3), np.uint8)
    rots = []
    for ang in range(0, 360, ANGLE_STEP):
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        M[:, 2] += [(D - w) / 2.0, (D - h) / 2.0]
        r = cv2.warpAffine(m, M, (D, D), flags=cv2.INTER_NEAREST)
        ring = (r - cv2.erode(r, k, iterations=1)).astype(np.float32)
        core = cv2.erode(r, k, iterations=1).astype(np.float32)
        if ring.sum() < 4:
            continue
        A3 = np.eye(3)
        A3[:2] = M
        rots.append((ang, ring, core, A3))
    f['c_rot'] = (D, rots)
    return f['c_rot']


def _coarse_candidates(fi, fj, k):
    """Rotation sweep: where does fj's edge lie along fi's edge without overlap?

    Returns 3x3 transforms mapping fj photo coords to fi photo coords.
    """
    c = fi['coarse']
    D, rots = _rotations(fj)
    hb, wb = fi['c_band'].shape
    pad = D
    band = np.zeros((hb + 2 * pad, wb + 2 * pad), np.float32)
    core = np.zeros_like(band)
    band[pad:pad + hb, pad:pad + wb] = fi['c_band']
    core[pad:pad + hb, pad:pad + wb] = fi['c_core']
    found = []
    for ang, ring, jcore, A3 in rots:
        # edge of fj lying in the band around fi (contact) minus overlap of the cores
        contact = cv2.matchTemplate(band, ring, cv2.TM_CCORR)
        overlap = cv2.matchTemplate(core, jcore, cv2.TM_CCORR)
        score = contact - OVERLAP_WEIGHT * overlap
        for _ in range(2):
            _, mx, _, loc = cv2.minMaxLoc(score)
            if mx <= 3:
                break
            found.append((float(mx), ang, loc, A3))
            x0, y0 = loc
            score[max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4] = -1e9
    found.sort(key=lambda r: -r[0])
    out = []
    for mx, ang, loc, A3 in found:
        if any(abs(((ang - a2 + 180) % 360) - 180) < 2 * ANGLE_STEP and abs(loc[0] - l2[0]) + abs(loc[1] - l2[1]) < 4
               for _, a2, l2, _ in out):
            continue
        out.append((mx, ang, loc, A3))
        if len(out) >= k:
            break
    transforms = []
    S = np.diag([c, c, 1.0])
    Sinv = np.diag([1 / c, 1 / c, 1.0])
    for mx, ang, loc, A3 in out:
        shift = np.array([[1, 0, loc[0] - pad], [0, 1, loc[1] - pad], [0, 0, 1]], float)
        to_crop_j = np.array([[1, 0, -fj['origin'][0]], [0, 1, -fj['origin'][1]], [0, 0, 1]], float)
        from_crop_i = np.array([[1, 0, fi['origin'][0]], [0, 1, fi['origin'][1]], [0, 0, 1]], float)
        T = from_crop_i @ Sinv @ shift @ A3 @ S @ to_crop_j
        transforms.append((T, mx))
    return transforms


def _seam_metrics(fi, fj, T, tree_i):
    """Contact, gap and colour agreement of fj placed with T next to fi."""
    pj = _apply(T, fj['pts'])
    d, nn = tree_i.query(pj, distance_upper_bound=CONTACT_DIST * 3)
    touch = d < CONTACT_DIST
    n_touch = int(touch.sum())
    if n_touch < 3:
        return 0.0, 99.0, 0.0, touch, nn
    contact = n_touch * STEP
    gap = float(np.median(d[touch]))
    ci = fi['colors'][nn[touch]]
    cj = fj['colors'][touch]
    dE = np.sqrt(((ci - cj) ** 2).sum(1))
    color = float(np.exp(-np.median(dE) / COLOR_TAU))
    return contact, gap, color, touch, nn


def _overlap(fi, fj, T):
    """Overlap area of fj (placed with T) and fi, as fraction of the smaller."""
    pi = fi['pts']
    pj = _apply(T, fj['pts'])
    allp = np.vstack([pi, pj])
    lo = np.floor(allp.min(0)) - 2
    hi = np.ceil(allp.max(0)) + 2
    size = (hi - lo).astype(int) + 1
    scale = 1.0
    if size.max() > 700:
        scale = 700.0 / size.max()
        size = np.ceil(size * scale).astype(int) + 1
    a = np.zeros((size[1], size[0]), np.uint8)
    b = np.zeros_like(a)
    cv2.fillPoly(a, [np.round((pi - lo) * scale).astype(np.int32)], 1)
    cv2.fillPoly(b, [np.round((pj - lo) * scale).astype(np.int32)], 1)
    inter = float(np.logical_and(a, b).sum())
    smaller = float(min(a.sum(), b.sum())) + 1e-9
    return inter / smaller


def _separate(fi, fj, T, tree_i):
    """Move fj outward along fi's edge normal until the two no longer overlap.

    ICP pulls worn edges into each other; real fragments touch at their
    highest points and keep a gap elsewhere.
    """
    pj = _apply(T, fj['pts'])
    d, nn = tree_i.query(pj, distance_upper_bound=CONTACT_DIST)
    ok = np.isfinite(d)
    if ok.sum() < 5:
        return T
    nrm = -fi['normals_in'][nn[ok]].mean(0)
    L = np.linalg.norm(nrm)
    if L < 1e-6:
        return T
    nrm /= L
    if _overlap(fi, fj, T) <= 0.002:
        return T
    lo, hi = 0.0, 10.0
    for _ in range(6):  # bisection on the push distance
        mid = 0.5 * (lo + hi)
        Tm = np.eye(3)
        Tm[:2, 2] = nrm * mid
        if _overlap(fi, fj, Tm @ T) <= 0.002:
            hi = mid
        else:
            lo = mid
    Tm = np.eye(3)
    Tm[:2, 2] = nrm * hi
    return Tm @ T


def match_pair(fi, fj, tree_i=None, k=CANDIDATES_PER_PAIR):
    """Return a list of verified candidate joins (best first).

    Each join: dict(T = 3x3 transform mapping fj photo coords onto fi's frame,
    score, contact, gap, color, overlap).
    """
    if tree_i is None:
        tree_i = cKDTree(fi['pts'])
    results = []
    for T0, coarse_score in _coarse_candidates(fi, fj, k):
        T = T0
        # Trimmed ICP over the touching part of the edge
        for it in range(8):
            pj = _apply(T, fj['pts'])
            d, nn = tree_i.query(pj, distance_upper_bound=CONTACT_DIST * (2.0 if it < 3 else 1.2))
            ok = np.isfinite(d)
            if ok.sum() < 8:
                break
            R, t = _kabsch(fj['pts'][ok], fi['pts'][nn[ok]])
            T_new = _to_h(R, t)
            # keep a small gap instead of pulling eroded edges into each other
            T = T_new
        contact, gap, color, _, _ = _seam_metrics(fi, fj, T, tree_i)
        if contact < MIN_CONTACT * 0.5:
            continue
        ov = _overlap(fi, fj, T)
        if ov > MAX_OVERLAP * 3:
            continue
        per = min(fi['perimeter'], fj['perimeter'])
        score = join_probability(contact, per, gap, color, ov, coarse_score)
        if ov > MAX_OVERLAP:
            score *= max(0.0, 1.0 - (ov - MAX_OVERLAP) / MAX_OVERLAP)
        results.append({'T': T, 'score': float(score), 'contact': float(contact), 'gap': gap,
                        'color': color, 'overlap': float(ov), 'coarse': coarse_score})
    # de-duplicate near-identical transforms
    results.sort(key=lambda r: -r['score'])
    unique = []
    for r in results:
        if all(np.abs(r['T'] - u['T'])[:2, 2].max() > 6 or
               abs(np.arctan2(r['T'][1, 0], r['T'][0, 0]) - np.arctan2(u['T'][1, 0], u['T'][0, 0])) > 0.05
               for u in unique):
            unique.append(r)
    for r in unique[:3]:
        r['T'] = _separate(fi, fj, r['T'], tree_i)
    return unique


# ---------------------------------------------------------------------------
# Global assembly
# ---------------------------------------------------------------------------
MIN_PROB = 0.12       # minimal join probability for a candidate join
MIN_SUPPORT = 0.2    # minimal summed probability of all contacts to place something
EVAL_PER_ROUND = 40   # candidate joins re-evaluated per round


def _pair_support(frags, trees, m, G_m, n, G_n):
    """Extra support from fragments m and n touching at the given poses.

    Returns None if they overlap, else a value in [0, 1] for contact length
    times colour continuity (0 if they do not touch).
    """
    fm, fn = frags[m], frags[n]
    T = np.linalg.inv(G_m) @ G_n          # n photo coords -> m photo coords
    pn = _apply(T, fn['pts'])
    pm_min, pm_max = fm['pts'].min(0), fm['pts'].max(0)
    if (pn.min(0) > pm_max + CONTACT_DIST).any() or (pm_min > pn.max(0) + CONTACT_DIST).any():
        return 0.0
    if _overlap(fm, fn, T) > MAX_OVERLAP:
        return None
    contact, gap, color, _, _ = _seam_metrics(fm, fn, T, trees[m])
    if contact < MIN_CONTACT * 0.5:
        return 0.0
    return float(min(1.0, contact / 150.0) * color)


def assemble(frags, progress=None):
    """frags: prepared fragments (prepare_all / prepare_fragment).

    Best-first greedy: repeatedly apply the candidate join whose placement is
    supported best by ALL contacts it creates (not only the joined pair) and
    does not overlap anything already placed.

    Returns dict(groups=[[idx...]], poses={idx: 3x3}, joins=[(i, j, p)],
    pair_candidates={(i, j): [...]})
    """
    n = len(frags)
    if n and 'coarse' not in frags[0]:
        set_coarse_scale(frags)
    trees = [cKDTree(f['pts']) for f in frags]
    edges = []
    pair_cands = {}
    total_pairs = max(1, n * (n - 1) // 2)
    done = 0
    for i in range(n):
        for j in range(i + 1, n):
            cands = match_pair(frags[i], frags[j], trees[i])
            pair_cands[(i, j)] = cands
            for c in cands[:3]:
                if c['score'] >= MIN_PROB and c['overlap'] <= MAX_OVERLAP:
                    edges.append((c['score'], i, j, c['T']))
            done += 1
            if progress:
                progress(done / total_pairs)
    edges.sort(key=lambda e: -e[0])

    group_of = {k: k for k in range(n)}
    groups = {k: [k] for k in range(n)}
    poses = {k: np.eye(3) for k in range(n)}
    joins = []

    while True:
        best = None
        evaluated = 0
        for prob, i, j, T in edges:
            gi, gj = group_of[i], group_of[j]
            if gi == gj:
                continue
            if evaluated >= EVAL_PER_ROUND:
                break
            evaluated += 1
            if len(groups[gi]) >= len(groups[gj]):
                fixed, moving, a_fix, a_mov, Tm = gi, gj, i, j, T
            else:
                fixed, moving, a_fix, a_mov, Tm = gj, gi, j, i, np.linalg.inv(T)
            corr = poses[a_fix] @ Tm @ np.linalg.inv(poses[a_mov])
            new_poses = {m: corr @ poses[m] for m in groups[moving]}
            support = prob
            for mv in groups[moving]:
                for fx in groups[fixed]:
                    sp = _pair_support(frags, trees, fx, poses[fx], mv, new_poses[mv])
                    if sp is None:
                        support = None
                        break
                    if {mv, fx} != {i, j}:
                        support += 0.5 * sp
                if support is None:
                    break
            if support is None:
                continue
            if best is None or support > best[0]:
                best = (support, fixed, moving, new_poses, i, j, prob)
        if best is None or best[0] < MIN_SUPPORT:
            break
        support, fixed, moving, new_poses, i, j, prob = best
        for m in groups[moving]:
            poses[m] = new_poses[m]
            group_of[m] = fixed
        groups[fixed].extend(groups[moving])
        del groups[moving]
        joins.append((i, j, float(prob)))

    group_list = sorted(groups.values(), key=lambda g: -len(g))
    return {'groups': group_list, 'poses': poses, 'joins': joins, 'pair_candidates': pair_cands}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_group(frags, poses, members, pad=20, bg=(236, 238, 233), outline=True):
    """Draw the fragments of one group in their assembled poses (BGR image)."""
    all_pts = np.vstack([_apply(poses[m], frags[m]['pts']) for m in members])
    lo = all_pts.min(0) - pad
    hi = all_pts.max(0) + pad
    W, H = (hi - lo).astype(int) + 1
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[:] = bg
    shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], float)
    for m in members:
        f = frags[m]
        # crop coords -> photo coords -> group frame -> canvas
        crop_to_photo = np.array([[1, 0, f['origin'][0]], [0, 1, f['origin'][1]], [0, 0, 1]], float)
        A = (shift @ poses[m] @ crop_to_photo)[:2]
        img = cv2.warpAffine(f['img'], A, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        msk = cv2.warpAffine(f['mask'], A, (W, H), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
        msk = msk[:, :, None]
        canvas = canvas * (1 - msk) + img.astype(np.float32) * msk
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if outline:
        for m in members:
            p = _apply(shift @ poses[m], frags[m]['pts'])
            cv2.polylines(out, [np.round(p).astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
    return out

def _pieces_to_assembly_items(pieces):
    """Rebuild crop image + mask for each analysed piece (photo coordinates)."""
    items, ids = [], []
    for p in pieces:
        url = p.get('thumbnailDataUrl') or ''
        contour = p.get('contour_global') or []
        if len(url) < 50 or len(contour) < 5:
            continue
        try:
            raw = base64.b64decode(url.split(',', 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            continue
        if img is None:
            continue
        ox, oy = p.get('offset') or [0, 0]
        shape = p.get('thumbnail_shape') or [img.shape[0], img.shape[1]]
        h, w = int(shape[0]), int(shape[1])
        if img.shape[0] != h or img.shape[1] != w:  # thumbnail was downscaled
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((h, w), np.uint8)
        c = np.array(contour, dtype=np.float64).reshape(-1, 2) - np.array([ox, oy], float)
        cv2.fillPoly(mask, [np.round(c).astype(np.int32)], 255)
        if (mask > 0).sum() < 50:
            continue
        items.append((img, mask, (float(ox), float(oy))))
        ids.append(p.get('id') or str(len(ids)))
    return items, ids


def assemble_pieces(pieces):
    """Assemble analysed pieces. Plain-Python result (used by py_assemble)."""
    import time as _time
    t0 = _time.time()
    items, ids = _pieces_to_assembly_items(pieces)
    frags, _scale = prepare_all(items)
    keep = [k for k, f in enumerate(frags) if f is not None]
    frags = [frags[k] for k in keep]
    ids = [ids[k] for k in keep]
    if len(frags) < 2:
        return {'groups': [], 'unplaced': ids, 'seconds': 0.0, 'n': len(frags)}
    res = assemble(frags)
    groups = []
    for g in res['groups']:
        if len(g) < 2:
            continue
        img = render_group(frags, res['poses'], g)
        joins = [{'a': ids[i], 'b': ids[j], 'p': round(p, 3)}
                 for (i, j, p) in res['joins'] if i in g and j in g]
        groups.append({'members': [ids[m] for m in g], 'imageDataUrl': cv2_to_dataurl(img), 'joins': joins})
    placed = {m for g in res['groups'] if len(g) > 1 for m in g}
    unplaced = [ids[k] for k in range(len(frags)) if k not in placed]
    return {'groups': groups, 'unplaced': unplaced, 'seconds': round(_time.time() - t0, 1), 'n': len(frags)}


def py_assemble(pieces_json):
    """Called from JavaScript: try to put the fragments back together."""
    try:
        result = assemble_pieces(pieces_json.to_py())
    except Exception as e:
        print(f'[ShardMind] Assembly error: {e}')
        result = {'groups': [], 'unplaced': [], 'seconds': 0.0, 'n': 0, 'error': str(e)[:200]}
    return to_js(result, dict_converter=js.Object.fromEntries)


# =============================================================================
# REGISTER ALL PYTHON FUNCTIONS FOR JAVASCRIPT
# =============================================================================

try:
    update_loading('Registriere Funktionen...')
    js.window.py_analyze = create_proxy(py_analyze)
    js.window.py_cluster = create_proxy(py_cluster)
    js.window.py_reconstruct = create_proxy(py_reconstruct)
    js.window.py_extract_decoration = create_proxy(py_extract_decoration)
    js.window.py_assemble = create_proxy(py_assemble)
    
    # Signal ready
    set_py_ready()
    print('ShardMind Python engine ready!')

except Exception as e:
    error_msg = f'Registrierungs-Fehler: {str(e)[:100]}'
    print(f'[ShardMind ERROR] {error_msg}')
    set_py_error(error_msg)
