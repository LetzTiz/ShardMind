// These async functions bridge JS <-> PyScript

async function callPyAnalysis(uint8Array, minArea, mode, separation, project) {
    if (!window.py_analyze) {
        console.error("Python not ready");
        return [];
    }
    try {
        const result = window.py_analyze(uint8Array, minArea, mode, separation, project);
        // Convert PyProxy to plain JS array
        if (result && typeof result.toJs === 'function') {
            return result.toJs({dict_converter: Object.fromEntries});
        }
        // Try to convert proxy to array
        const arr = [];
        if (result && result.length !== undefined) {
            for (let i = 0; i < result.length; i++) {
                const item = result[i];
                if (typeof item.toJs === 'function') {
                    arr.push(item.toJs({dict_converter: Object.fromEntries}));
                } else {
                    arr.push(item);
                }
            }
        }
        return arr;
    } catch (err) {
        console.error("Analysis error:", err);
        return [];
    }
}

async function callPyClustering(pieces, threshold) {
    if (!window.py_cluster) {
        console.error("Python not ready");
        return pieces.map(() => 0);
    }
    try {
        // Convert pieces to simple objects for Python
        const simplified = pieces.map(p => ({
            color_features: p.color_features || [],
            material: p.material || '',
            area: p.area || 0,
            solidity: p.solidity || 0,
        }));
        const result = window.py_cluster(simplified, threshold);
        if (result && typeof result.toJs === 'function') {
            return result.toJs();
        }
        const arr = [];
        for (let i = 0; i < result.length; i++) arr.push(result[i]);
        return arr;
    } catch (err) {
        console.error("Clustering error:", err);
        return pieces.map(() => 0);
    }
}

async function callPyReconstruction(pieces, canvasSize) {
    if (!window.py_reconstruct) {
        console.error("Python not ready");
        return null;
    }
    try {
        const simplified = pieces.map(p => ({
            thumbnailDataUrl: p.thumbnailDataUrl || '',
            offset: p.offset || [0, 0],
            centroid: p.centroid || [0, 0],
            contour_global: p.contour_global || [],
            color_features: p.color_features || [],
        }));
        const result = window.py_reconstruct(simplified, canvasSize);
        if (result && typeof result.toJs === 'function') {
            return result.toJs({dict_converter: Object.fromEntries});
        }
        return result;
    } catch (err) {
        console.error("Reconstruction error:", err);
        return null;
    }
}

// Put fragments back together by their break edges (Python: py_assemble)
async function callPyAssembly(pieces) {
    if (!window.py_assemble) {
        console.error("Python not ready");
        return null;
    }
    try {
        const simplified = pieces.map(p => ({
            id: p.id,
            thumbnailDataUrl: p.thumbnailDataUrl || '',
            offset: p.offset || [0, 0],
            contour_global: p.contour_global || [],
            thumbnail_shape: p.thumbnail_shape || null,
        }));
        const result = window.py_assemble(simplified);
        if (result && typeof result.toJs === 'function') {
            return result.toJs({dict_converter: Object.fromEntries});
        }
        return result;
    } catch (err) {
        console.error("Assembly error:", err);
        return null;
    }
}
