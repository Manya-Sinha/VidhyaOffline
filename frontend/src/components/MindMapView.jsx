import { useEffect, useMemo, useRef, useState } from 'react';
import { explainMindMapNode } from '../api/ai';

const BRANCH_COLORS = [
  '#147253',
  '#0f766e',
  '#1d4ed8',
  '#b45309',
  '#7e22ce',
  '#be123c',
];

const LEVEL_WIDTHS = [210, 196, 196, 184];
const LEVEL_GAPS_X = 74;
const ROW_MIN_HEIGHT = 70;
const LINE_HEIGHT = 17;
const PAD_X = 28;
const PAD_Y = 30;
const EXPORT_FONT = '"Segoe UI", "Nirmala UI", "Noto Sans Devanagari", system-ui, sans-serif';

function splitGraphemes(text) {
  if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
    const seg = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
    return Array.from(seg.segment(text), (s) => s.segment);
  }
  return Array.from(text);
}

function wrapLabelLines(label, maxChars = 21, maxLines = 3) {
  const words = String(label || '').trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [''];
  const lines = [];
  let current = '';

  const pushWord = (word) => {
    const test = current ? `${current} ${word}` : word;
    if (splitGraphemes(test).length <= maxChars) {
      current = test;
      return;
    }
    if (current) {
      lines.push(current);
      current = '';
    }
    const chars = splitGraphemes(word);
    if (chars.length <= maxChars) {
      current = word;
    } else {
      for (let i = 0; i < chars.length; i += maxChars - 1) {
        const slice = chars.slice(i, i + maxChars - 1).join('');
        const isLast = i + (maxChars - 1) >= chars.length;
        lines.push(isLast ? slice : `${slice}-`);
      }
    }
  };

  for (const w of words) {
    pushWord(w);
  }
  if (current) lines.push(current);

  if (lines.length > maxLines) {
    const trimmed = lines.slice(0, maxLines);
    const lastChars = splitGraphemes(trimmed[maxLines - 1]);
    trimmed[maxLines - 1] = `${lastChars.slice(0, Math.max(1, maxChars - 1)).join('')}…`;
    return trimmed;
  }
  return lines;
}

function countHiddenDescendants(node) {
  const children = Array.isArray(node?.children) ? node.children : [];
  let total = children.length;
  for (const child of children) {
    total += countHiddenDescendants(child);
  }
  return total;
}

function findNodeAndPath(root, targetId, trail = []) {
  if (!root) return null;
  const nextTrail = [...trail, root];
  if (root.id === targetId) return { node: root, trail: nextTrail };
  for (const child of root.children || []) {
    const hit = findNodeAndPath(child, targetId, nextTrail);
    if (hit) return hit;
  }
  return null;
}

function collectExpandableIds(node, minDepth = 0, depth = 0, out = []) {
  if (!node) return out;
  if (Array.isArray(node.children) && node.children.length > 0 && depth >= minDepth) {
    out.push(node.id);
  }
  for (const child of node.children || []) {
    collectExpandableIds(child, minDepth, depth + 1, out);
  }
  return out;
}

function layoutMindMap(root, collapsedIds) {
  if (!root) return { nodes: [], edges: [], width: 760, height: 320 };

  const estimateNodeHeight = (node, depth) => {
    const lines = wrapLabelLines(node.label, depth === 0 ? 20 : 19, 3);
    const extraBadgeRow = node.page > 0 ? 14 : 0;
    return Math.max(48, 22 + lines.length * LINE_HEIGHT + extraBadgeRow);
  };

  const visibleSubtreeUnits = (node, depth = 0) => {
    const children = Array.isArray(node.children) ? node.children : [];
    const boxH = estimateNodeHeight(node, depth);
    const baseUnits = Math.max(1, Math.ceil((boxH + 22) / ROW_MIN_HEIGHT));
    if (!children.length || collapsedIds.has(node.id)) {
      return baseUnits;
    }
    const childSum = children.reduce((acc, child) => acc + visibleSubtreeUnits(child, depth + 1), 0);
    return Math.max(baseUnits, childSum);
  };

  const nodes = [];
  const edges = [];

  let xCursor = PAD_X;
  const colX = LEVEL_WIDTHS.map((w) => {
    const x = xCursor;
    xCursor += w + LEVEL_GAPS_X;
    return x;
  });

  const place = (node, depth, topY, heightPx, branchColor, parentAnchor) => {
    const width = LEVEL_WIDTHS[Math.min(depth, LEVEL_WIDTHS.length - 1)];
    const lines = wrapLabelLines(node.label, depth === 0 ? 20 : 19, 3);
    const hasChildren = Array.isArray(node.children) && node.children.length > 0;
    const isCollapsed = hasChildren && collapsedIds.has(node.id);
    const boxH = estimateNodeHeight(node, depth);
    const x = colX[Math.min(depth, colX.length - 1)];
    const centerY = topY + heightPx / 2;
    const y = centerY - boxH / 2;

    nodes.push({
      id: node.id,
      raw: node,
      depth,
      x,
      y,
      w: width,
      h: boxH,
      centerY,
      lines,
      color: branchColor,
      hasChildren,
      isCollapsed,
      hiddenCount: isCollapsed ? countHiddenDescendants(node) : 0,
    });

    if (parentAnchor) {
      const x1 = parentAnchor.x;
      const y1 = parentAnchor.y;
      const x2 = x;
      const y2 = centerY;
      const cx1 = x1 + (x2 - x1) * 0.48;
      const cx2 = x2 - (x2 - x1) * 0.48;
      edges.push({
        id: `${parentAnchor.id}->${node.id}`,
        d: `M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`,
        color: branchColor,
      });
    }

    if (hasChildren && !isCollapsed) {
      const totalUnits = node.children.reduce(
        (acc, child) => acc + visibleSubtreeUnits(child, depth + 1),
        0
      );
      let cursorY = topY;
      node.children.forEach((child, idx) => {
        const units = visibleSubtreeUnits(child, depth + 1);
        const slotH = (units / totalUnits) * heightPx;
        const childColor = depth === 0 ? BRANCH_COLORS[idx % BRANCH_COLORS.length] : branchColor;
        place(child, depth + 1, cursorY, slotH, childColor, {
          id: node.id,
          x: x + width,
          y: centerY,
        });
        cursorY += slotH;
      });
    }
  };

  const totalUnits = visibleSubtreeUnits(root, 0);
  const innerHeight = Math.max(240, totalUnits * ROW_MIN_HEIGHT);
  place(root, 0, PAD_Y, innerHeight, BRANCH_COLORS[0], null);

  const maxRight = nodes.reduce((m, n) => Math.max(m, n.x + n.w + 36), 600);
  const maxBottom = nodes.reduce((m, n) => Math.max(m, n.y + n.h + PAD_Y), 300);

  return {
    nodes,
    edges,
    width: Math.ceil(maxRight),
    height: Math.ceil(maxBottom),
  };
}

function escapeXml(str) {
  return String(str || '')
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function buildPrintableSvgString(layout, mapTitle, sourceRef) {
  const headerH = 54;
  const width = layout.width;
  const height = layout.height + headerH;

  const edgesXml = layout.edges
    .map(
      (e) =>
        `<path d="${e.d}" fill="none" stroke="${e.color}" stroke-width="2.2" stroke-opacity="0.72" />`
    )
    .join('');

  const nodesXml = layout.nodes
    .map((n) => {
      const fill = n.depth === 0 ? '#147253' : n.depth === 1 ? '#eef7f2' : '#ffffff';
      const stroke = n.color;
      const textFill = n.depth === 0 ? '#ffffff' : '#12261e';
      const subFill = n.depth === 0 ? '#d8f3e5' : '#4b6358';
      const tspans = n.lines
        .map((line, i) => {
          const ly = n.y + 22 + i * LINE_HEIGHT;
          return `<text x="${n.x + 12}" y="${ly}" font-family='${EXPORT_FONT}' font-size="${n.depth === 0 ? 13.5 : 12.5}" font-weight="${n.depth <= 1 ? 700 : 600}" fill="${textFill}">${escapeXml(line)}</text>`;
        })
        .join('');
      const pageBadge = n.raw.page > 0
        ? `<text x="${n.x + 12}" y="${n.y + n.h - 10}" font-family='${EXPORT_FONT}' font-size="10.5" font-weight="600" fill="${subFill}">Page ${n.raw.page}</text>`
        : '';
      const collapsedBadge = n.isCollapsed
        ? `<circle cx="${n.x + n.w}" cy="${n.centerY}" r="11" fill="${n.color}" stroke="#ffffff" stroke-width="1.5" /><text x="${n.x + n.w}" y="${n.centerY + 4}" text-anchor="middle" font-family='${EXPORT_FONT}' font-size="10" font-weight="700" fill="#ffffff">+${n.hiddenCount}</text>`
        : '';
      return (
        `<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="11" fill="${fill}" stroke="${stroke}" stroke-width="${n.depth === 0 ? 2.5 : 1.7}" />`
        + tspans
        + pageBadge
        + collapsedBadge
      );
    })
    .join('');

  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`
    + `<rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff" />`
    + `<text x="28" y="28" font-family='${EXPORT_FONT}' font-size="17" font-weight="700" fill="#0e563e">${escapeXml(mapTitle)}</text>`
    + `<text x="28" y="46" font-family='${EXPORT_FONT}' font-size="11" fill="#4b6358">${escapeXml(sourceRef || 'Vidhya Offline Mind Map')}</text>`
    + `<line x1="28" y1="${headerH - 2}" x2="${width - 28}" y2="${headerH - 2}" stroke="#d5e2db" stroke-width="1" />`
    + `<g transform="translate(0, ${headerH})">${edgesXml}${nodesXml}</g>`
    + `</svg>`
  );
}

export async function exportMindMapToPng(layout, mapTitle, sourceRef) {
  const svgString = buildPrintableSvgString(layout, mapTitle, sourceRef);
  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Could not render SVG image for PNG export.'));
      image.src = url;
    });

    const scale = 2;
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, img.width * scale);
    canvas.height = Math.max(1, img.height * scale);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0);

    const pngBlob = await new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error('PNG encoding failed in browser canvas.'));
      }, 'image/png');
    });

    const safeName = (mapTitle || 'vidhya_mind_map')
      .replace(/[^a-zA-Z0-9\u0900-\u097F._-]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 64) || 'vidhya_mind_map';

    const dlUrl = URL.createObjectURL(pngBlob);
    const anchor = document.createElement('a');
    anchor.href = dlUrl;
    anchor.download = `${safeName}.png`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(dlUrl);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function MindMapView({
  result,
  filename = '',
  profile = null,
  onUpdateNodeDetail,
  onRegisterPngExporter = null,
}) {
  const [collapsedIds, setCollapsedIds] = useState(() => new Set());
  const [selectedId, setSelectedId] = useState('root');
  const [zoom, setZoom] = useState(1);
  const [explainingId, setExplainingId] = useState('');
  const [explainError, setExplainError] = useState('');
  const [exportStatus, setExportStatus] = useState('');
  const viewportRef = useRef(null);

  const root = result?.root || null;
  const rootKey = `${result?.title || ''}:${root?.label || ''}`;

  useEffect(() => {
    setCollapsedIds(new Set());
    setSelectedId(root?.id || 'root');
    setExplainError('');
    setExportStatus('');
  }, [rootKey, root?.id]);

  const layout = useMemo(() => layoutMindMap(root, collapsedIds), [root, collapsedIds]);
  const selectedMatch = useMemo(() => findNodeAndPath(root, selectedId) || findNodeAndPath(root, 'root'), [root, selectedId]);
  const selectedNode = selectedMatch?.node || null;
  const selectedTrail = selectedMatch?.trail || [];

  useEffect(() => {
    if (!onRegisterPngExporter) return undefined;
    const handler = async () => {
      setExportStatus('');
      await exportMindMapToPng(
        layout,
        result?.title || root?.label || 'Study Mind Map',
        result?.source_reference || ''
      );
      setExportStatus('PNG downloaded.');
    };
    onRegisterPngExporter(handler);
    return () => onRegisterPngExporter(null);
  }, [layout, onRegisterPngExporter, result?.source_reference, result?.title, root?.label]);

  function toggleCollapse(nodeId) {
    setCollapsedIds((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) {
        next.delete(nodeId);
      } else {
        next.add(nodeId);
      }
      return next;
    });
  }

  function handleExpandAll() {
    setCollapsedIds(new Set());
  }

  function handleCollapseBranches() {
    if (!root) return;
    setCollapsedIds(new Set(collectExpandableIds(root, 1)));
  }

  async function handleExplainSelected() {
    if (!selectedNode || explainingId) return;
    setExplainingId(selectedNode.id);
    setExplainError('');
    try {
      const data = await explainMindMapNode({
        filename: filename || '',
        topic: result?.topic || result?.title || '',
        nodeLabel: selectedNode.label,
        parentPath: selectedTrail.map((n) => n.label),
        nodeSummary: selectedNode.summary || '',
        page: selectedNode.page || null,
        profile,
      });
      onUpdateNodeDetail?.(selectedNode.id, {
        detailedExplanation: data.explanation,
        detailedExample: data.example || '',
        ...(data.page ? { page: data.page, source_reference: data.source_reference } : {}),
      });
    } catch (err) {
      setExplainError(err.message);
    } finally {
      setExplainingId('');
    }
  }

  if (!root) {
    return <p className="empty-prompt">No mind map structure available.</p>;
  }

  const branchTotal = root.children?.length || 0;
  const subTotal = (root.children || []).reduce((n, b) => n + (b.children?.length || 0), 0);

  return (
    <div className="mindmap-view">
      <div className="mindmap-toolbar">
        <div className="mindmap-toolbar-group">
          <button type="button" className="button button-secondary refresh-button" onClick={handleExpandAll}>
            Expand all
          </button>
          <button type="button" className="button button-secondary refresh-button" onClick={handleCollapseBranches}>
            Collapse branches
          </button>
        </div>

        <div className="mindmap-toolbar-group" role="group" aria-label="Mind map zoom">
          <button
            type="button"
            className="button button-secondary refresh-button"
            onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.15).toFixed(2))))}
            aria-label="Zoom out"
          >
            −
          </button>
          <span className="mindmap-zoom-label">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="button button-secondary refresh-button"
            onClick={() => setZoom((z) => Math.min(1.5, Number((z + 0.15).toFixed(2))))}
            aria-label="Zoom in"
          >
            +
          </button>
          <button
            type="button"
            className="button button-secondary refresh-button"
            onClick={() => setZoom(1)}
          >
            Reset
          </button>
        </div>

        <span className="result-meta">
          {branchTotal} branches · {subTotal} subtopics · Click any node to read or expand
        </span>
      </div>

      {exportStatus && (
        <p className="status-message" role="status" style={{ marginBottom: '10px' }}>{exportStatus}</p>
      )}

      <div className="mindmap-workspace">
        <div className="mindmap-canvas-wrap" ref={viewportRef}>
          <svg
            className="mindmap-svg"
            width={Math.round(layout.width * zoom)}
            height={Math.round(layout.height * zoom)}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            role="img"
            aria-label={`Interactive mind map for ${result.title || root.label}`}
          >
            {layout.edges.map((edge) => (
              <path
                key={edge.id}
                d={edge.d}
                fill="none"
                stroke={edge.color}
                strokeWidth="2.2"
                strokeOpacity="0.65"
              />
            ))}

            {layout.nodes.map((n) => {
              const isSelected = selectedNode?.id === n.id;
              const isRoot = n.depth === 0;
              return (
                <g key={n.id} className="mindmap-node-group">
                  <g
                    role="button"
                    tabIndex={0}
                    aria-pressed={isSelected}
                    aria-label={`${n.raw.label}${n.raw.page ? `, Page ${n.raw.page}` : ''}`}
                    className={`mindmap-node ${isSelected ? 'is-selected' : ''} ${isRoot ? 'is-root' : ''}`}
                    onClick={() => setSelectedId(n.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedId(n.id);
                      }
                    }}
                  >
                    <rect
                      x={n.x}
                      y={n.y}
                      width={n.w}
                      height={n.h}
                      rx="11"
                      className="mindmap-node-rect"
                      style={{
                        '--node-accent': n.color,
                      }}
                    />
                    {n.lines.map((line, lineIdx) => (
                      <text
                        key={lineIdx}
                        x={n.x + 12}
                        y={n.y + 22 + lineIdx * LINE_HEIGHT}
                        className={`mindmap-node-text ${isRoot ? 'is-root-text' : ''}`}
                      >
                        {line}
                      </text>
                    ))}
                    {n.raw.page > 0 && (
                      <text
                        x={n.x + 12}
                        y={n.y + n.h - 10}
                        className={`mindmap-node-page ${isRoot ? 'is-root-subtext' : ''}`}
                      >
                        Page {n.raw.page}
                      </text>
                    )}
                  </g>

                  {n.hasChildren && (
                    <g
                      role="button"
                      tabIndex={0}
                      className="mindmap-toggle-btn"
                      aria-label={
                        n.isCollapsed
                          ? `Expand ${n.raw.label} (${n.hiddenCount} hidden items)`
                          : `Collapse ${n.raw.label}`
                      }
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleCollapse(n.id);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          e.stopPropagation();
                          toggleCollapse(n.id);
                        }
                      }}
                    >
                      <circle
                        cx={n.x + n.w}
                        cy={n.centerY}
                        r={n.isCollapsed ? 12 : 10}
                        fill={n.color}
                        stroke="#ffffff"
                        strokeWidth="2"
                      />
                      <text
                        x={n.x + n.w}
                        y={n.centerY + 4}
                        textAnchor="middle"
                        className="mindmap-toggle-text"
                      >
                        {n.isCollapsed ? `+${n.hiddenCount}` : '−'}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        <aside className="mindmap-inspector panel" aria-live="polite" aria-label="Selected concept explanation">
          {selectedNode ? (
            <>
              <div className="mindmap-inspector-head">
                <p className="mindmap-breadcrumb">
                  {selectedTrail.map((item) => item.label).join(' › ')}
                </p>
                {selectedNode.page > 0 && (
                  <span className="summary-page-badge">Page {selectedNode.page}</span>
                )}
              </div>
              <h3 className="mindmap-inspector-title">{selectedNode.label}</h3>
              <p className="mindmap-inspector-summary">{selectedNode.summary}</p>

              {selectedNode.detailedExplanation ? (
                <div className="mindmap-detail-box">
                  <p className="mindmap-detail-label">Detailed explanation</p>
                  <p>{selectedNode.detailedExplanation}</p>
                  {selectedNode.detailedExample && (
                    <p className="mindmap-detail-example">
                      <strong>Example:</strong> {selectedNode.detailedExample}
                    </p>
                  )}
                  {selectedNode.source_reference && (
                    <p className="result-meta" style={{ marginTop: '6px' }}>
                      Source: {selectedNode.source_reference}
                    </p>
                  )}
                </div>
              ) : (
                <button
                  type="button"
                  className="button refresh-button"
                  disabled={explainingId === selectedNode.id}
                  onClick={handleExplainSelected}
                >
                  {explainingId === selectedNode.id
                    ? 'Explaining locally…'
                    : 'Explain this node in detail'}
                </button>
              )}

              {explainError && (
                <p className="error-message" role="alert" style={{ marginTop: '8px' }}>
                  {explainError}
                </p>
              )}

              {selectedNode.children?.length > 0 && (
                <div className="mindmap-sub-list">
                  <p className="mindmap-detail-label">
                    Connected concepts ({selectedNode.children.length})
                  </p>
                  <div className="mindmap-chip-row">
                    {selectedNode.children.map((child) => (
                      <button
                        key={child.id}
                        type="button"
                        className="topic-chip"
                        onClick={() => {
                          setCollapsedIds((prev) => {
                            if (!prev.has(selectedNode.id)) return prev;
                            const next = new Set(prev);
                            next.delete(selectedNode.id);
                            return next;
                          });
                          setSelectedId(child.id);
                        }}
                      >
                        {child.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </>
          ) : (
            <p className="empty-prompt">Tap any node in the mind map to read its explanation.</p>
          )}
        </aside>
      </div>
    </div>
  );
}

export default MindMapView;
