import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

function hasWebGL(): boolean {
  try {
    const c = document.createElement('canvas');
    return !!(c.getContext('webgl2') || c.getContext('webgl'));
  } catch {
    return false;
  }
}

export type FieldMode = 'full' | 'rank20' | 'rank5';

/* 7x7 digit silhouettes for digits 0–9 fed from the left into the Neural-Earth sphere */
const ALL_DIGIT_PATTERNS: number[][][] = [
  // 0
  [
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
  ],
  // 1
  [
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0],
  ],
  // 2
  [
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0],
  ],
  // 3
  [
    [0, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
  ],
  // 4
  [
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 1, 0, 0],
    [0, 0, 1, 0, 1, 0, 0],
    [0, 1, 0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0],
  ],
  // 5
  [
    [0, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 1, 0],
    [0, 0, 1, 1, 1, 0, 0],
  ],
  // 6
  [
    [0, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
  ],
  // 7
  [
    [0, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0],
  ],
  // 8
  [
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
  ],
  // 9
  [
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 0],
  ],
];
const CYCLE_DIGITS = [3, 7, 5, 8, 2];

const ATMO_VERT = `
  varying vec3 vNormal;
  varying vec3 vViewPos;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const ATMO_FRAG = `
  uniform float uRankFactor;
  uniform float uPulse;
  uniform float uOpacity;
  varying vec3 vNormal;
  varying vec3 vViewPos;
  void main() {
    float ndotv = max(0.0, dot(normalize(vNormal), normalize(vViewPos)));
    float fresnel = pow(1.0 - ndotv, 2.8);
    float rim = pow(1.0 - ndotv, 5.5);
    vec3 emerald = vec3(0.06, 0.72, 0.51);
    vec3 white = vec3(0.96, 0.96, 0.97);
    vec3 col = mix(emerald, white, rim * 0.45 + uPulse * 0.35);
    float alpha = (fresnel * (0.30 + 0.20 * uRankFactor) + rim * 0.36 + uPulse * fresnel * 0.35) * uOpacity;
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.9));
  }
`;

const GLOBE_VERT = `
  varying vec3 vNormal;
  varying vec3 vPos;
  varying vec3 vViewPos;
  void main() {
    vPos = position;
    vNormal = normalize(normalMatrix * normal);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const GLOBE_FRAG = `
  uniform float uPulse;
  uniform float uPulseAngle;
  uniform float uOpacity;
  varying vec3 vNormal;
  varying vec3 vPos;
  varying vec3 vViewPos;
  void main() {
    vec3 p = normalize(vPos);
    float lat = asin(clamp(p.y, -1.0, 1.0));
    float lon = atan(p.z, p.x);
    float grid = max(
      smoothstep(0.992, 0.999, abs(cos(lat * 6.0))),
      smoothstep(0.992, 0.999, abs(cos(lon * 6.0)))
    ) * 0.16;

    float wave = exp(-abs(sin((lon - uPulseAngle) * 0.5)) * 18.0) * uPulse;
    float diff = max(0.0, dot(normalize(vNormal), normalize(vec3(0.6, 0.55, 0.7))));
    float rim = pow(1.0 - max(0.0, dot(normalize(vNormal), normalize(vViewPos))), 2.5);

    vec3 base = mix(vec3(0.035, 0.035, 0.04), vec3(0.11, 0.11, 0.12), diff);
    vec3 emerald = vec3(0.06, 0.72, 0.51);
    vec3 silver = vec3(0.7, 0.7, 0.73);
    gl_FragColor = vec4(base + silver * grid + vec3(0.95) * rim * 0.25 + emerald * wave * 0.85, 0.98 * uOpacity);
  }
`;

/**
 * Compute continuous visual rank factor in [0.10, 1.0] from either numeric rank
 * or discrete fieldMode preset.
 */
function resolveRankFactor(fieldMode: FieldMode, rank?: number | null): number {
  if (typeof rank === 'number') {
    if (rank >= 64) return 1.0;
    // Smooth perceptual mapping: k=5 -> ~0.12, k=10 -> ~0.22, k=20 -> ~0.40, k=30 -> ~0.55, k=50 -> ~0.82
    return Math.max(0.1, Math.min(1.0, 0.04 + Math.pow(rank / 64, 0.85) * 0.96));
  }
  return fieldMode === 'full' ? 1.0 : fieldMode === 'rank20' ? 0.44 : 0.15;
}

/**
 * Hybrid Neural-Earth CNN Visualization:
 * Combines the flowing earth.nullschool.net sphere with authentic neural-network
 * input digit pixels (left) -> flowing latent weight globe OR split low-rank A·B
 * factorization disks (center) -> 10 output digit nodes (right).
 */
export default function NeuralEarthNet3D({
  fieldMode = 'full',
  rank,
  splitView = false,
  method = 'Truncated SVD',
  showConduits = true,
  activeDigit = null,
  autoRotate = true,
  selectedLayer = 'fc1',
  onSelectLayer,
  scrollProgress,
  pulseTrigger = 0,
  interactive = true,
  showLabels = true,
}: {
  fieldMode?: FieldMode;
  rank?: number | null;
  splitView?: boolean;
  method?: 'Truncated SVD' | 'Randomized SVD';
  showConduits?: boolean;
  activeDigit?: number | null;
  autoRotate?: boolean;
  selectedLayer?: 'conv2' | 'fc1';
  onSelectLayer?: (l: 'conv2' | 'fc1') => void;
  scrollProgress?: number;
  pulseTrigger?: number;
  interactive?: boolean;
  showLabels?: boolean;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const fieldRef = useRef<FieldMode>(fieldMode);
  const rankRef = useRef<number | null | undefined>(rank);
  const splitRef = useRef(splitView);
  const methodRef = useRef(method);
  const conduitsRef = useRef(showConduits);
  const digitRef = useRef<number | null>(activeDigit);
  const autoRotRef = useRef(autoRotate);
  const selectedRef = useRef(selectedLayer);
  const scrollRef = useRef(scrollProgress);
  const showLabelsRef = useRef(showLabels);
  const pulseRef = useRef(0);
  const pulseAngleRef = useRef(0);
  const [supported, setSupported] = useState(true);
  const [tags, setTags] = useState<{ id: string; title: string; sub: string; x: number; y: number; visible: boolean }[]>([]);

  useEffect(() => { fieldRef.current = fieldMode; }, [fieldMode]);
  useEffect(() => { rankRef.current = rank; }, [rank]);
  useEffect(() => { splitRef.current = splitView; }, [splitView]);
  useEffect(() => { methodRef.current = method; }, [method]);
  useEffect(() => { conduitsRef.current = showConduits; }, [showConduits]);
  useEffect(() => { digitRef.current = activeDigit; }, [activeDigit]);
  useEffect(() => { autoRotRef.current = autoRotate; }, [autoRotate]);
  useEffect(() => { selectedRef.current = selectedLayer; }, [selectedLayer]);
  useEffect(() => { scrollRef.current = scrollProgress; }, [scrollProgress]);
  useEffect(() => { showLabelsRef.current = showLabels; }, [showLabels]);
  useEffect(() => { if (pulseTrigger > 0) pulseRef.current = 1.0; }, [pulseTrigger]);

  useEffect(() => {
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (!hasWebGL() || reduced) { setSupported(false); return; }
    const host = hostRef.current;
    if (!host) return;

    const w = host.clientWidth || window.innerWidth;
    const h = host.clientHeight || window.innerHeight;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 120);
    camera.position.set(0, 0.9, 13.8);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const root = new THREE.Group();
    scene.add(root);

    // Background monochrome starfield
    const starCount = 380;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 18 + Math.random() * 24;
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      starPos[i * 3] = r * Math.sin(ph) * Math.cos(th);
      starPos[i * 3 + 1] = r * Math.cos(ph);
      starPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xf4f4f5, size: 0.05, transparent: true, opacity: 0.36, depthWrite: false })));

    // -------------------------------------------------------------------------
    // CENTER: Living Flowing Neural-Manifold Earth Sphere (conv2 + fc1)
    // -------------------------------------------------------------------------
    const GLOBE_R = 2.45;
    const globeGroup = new THREE.Group();
    root.add(globeGroup);

    // Ghost wireframe shell representing ORIGINAL uncompressed weight capacity
    const ghostMat = new THREE.MeshBasicMaterial({
      color: 0xa1a1aa,
      wireframe: true,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    const ghostShell = new THREE.Mesh(new THREE.SphereGeometry(GLOBE_R, 20, 14), ghostMat);
    root.add(ghostShell);

    const globeUniforms = { uPulse: { value: 0 }, uPulseAngle: { value: 0 }, uOpacity: { value: 1.0 } };
    const globeMesh = new THREE.Mesh(
      new THREE.SphereGeometry(GLOBE_R, 64, 64),
      new THREE.ShaderMaterial({
        vertexShader: GLOBE_VERT,
        fragmentShader: GLOBE_FRAG,
        uniforms: globeUniforms,
        transparent: true,
      })
    );
    globeGroup.add(globeMesh);

    const atmoUniforms = { uRankFactor: { value: 1.0 }, uPulse: { value: 0 }, uOpacity: { value: 1.0 } };
    globeGroup.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(GLOBE_R * 1.13, 56, 56),
        new THREE.ShaderMaterial({
          vertexShader: ATMO_VERT,
          fragmentShader: ATMO_FRAG,
          uniforms: atmoUniforms,
          transparent: true,
          blending: THREE.AdditiveBlending,
          side: THREE.BackSide,
          depthWrite: false,
        })
      )
    );

    // 1,100 continuous flowing streamlines (earth.nullschool.net) across the sphere
    const STREAM_COUNT = 1100;
    const sPos = new Float32Array(STREAM_COUNT * 6);
    const sCol = new Float32Array(STREAM_COUNT * 6);
    const sLat = new Float32Array(STREAM_COUNT);
    const sLon = new Float32Array(STREAM_COUNT);
    const sSpd = new Float32Array(STREAM_COUNT);
    const sAmp = new Float32Array(STREAM_COUNT);
    const sPh = new Float32Array(STREAM_COUNT);
    const sTier = new Float32Array(STREAM_COUNT);
    const cEm = new THREE.Color(0x10b981);
    const cEmB = new THREE.Color(0x34d399);
    const cWh = new THREE.Color(0xf4f4f5);
    const cGr = new THREE.Color(0xa1a1aa);

    for (let i = 0; i < STREAM_COUNT; i++) {
      sLat[i] = Math.asin(2 * Math.random() - 1) * 0.94;
      sLon[i] = Math.random() * Math.PI * 2;
      sSpd[i] = 0.0024 + Math.random() * 0.0055;
      sAmp[i] = 0.08 + Math.random() * 0.22;
      sPh[i] = Math.random() * Math.PI * 2;
      sTier[i] = Math.random();
      const c = i % 5 === 0 ? cWh : i % 3 === 0 ? cEmB : i % 2 === 0 ? cEm : cGr;
      sCol[i * 6] = c.r * 0.2;
      sCol[i * 6 + 1] = c.g * 0.2;
      sCol[i * 6 + 2] = c.b * 0.2;
      sCol[i * 6 + 3] = c.r;
      sCol[i * 6 + 4] = c.g;
      sCol[i * 6 + 5] = c.b;
    }
    const streamGeo = new THREE.BufferGeometry();
    streamGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
    streamGeo.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
    const streamMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    globeGroup.add(new THREE.LineSegments(streamGeo, streamMat));

    // -------------------------------------------------------------------------
    // SPLIT LOW-RANK FACTORIZATION: A = UₖΣₖ (left disk) · B = Vₖᵀ (right disk)
    // Connected by rank-k bottleneck beams showing k(m+n) << m·n
    // -------------------------------------------------------------------------
    const splitGroup = new THREE.Group();
    root.add(splitGroup);

    const diskGeo = new THREE.CylinderGeometry(2.05, 2.05, 0.22, 48);
    diskGeo.rotateZ(Math.PI / 2);
    const diskMatA = new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.0, wireframe: false });
    const diskWireMatA = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.0, wireframe: true });
    const diskMatB = new THREE.MeshBasicMaterial({ color: 0xe4e4e7, transparent: true, opacity: 0.0, wireframe: false });
    const diskWireMatB = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.0, wireframe: true });

    const factorA = new THREE.Group();
    factorA.add(new THREE.Mesh(diskGeo, diskMatA));
    factorA.add(new THREE.Mesh(diskGeo, diskWireMatA));
    const rimA = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.035, 12, 64), new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.0 }));
    rimA.rotation.y = Math.PI / 2;
    factorA.add(rimA);
    splitGroup.add(factorA);

    const factorB = new THREE.Group();
    factorB.add(new THREE.Mesh(diskGeo, diskMatB));
    factorB.add(new THREE.Mesh(diskGeo, diskWireMatB));
    const rimB = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.035, 12, 64), new THREE.MeshBasicMaterial({ color: 0xfafafa, transparent: true, opacity: 0.0 }));
    rimB.rotation.y = Math.PI / 2;
    factorB.add(rimB);
    splitGroup.add(factorB);

    // 32 rank-k bottleneck beams connecting Factor A to Factor B
    const MAX_BEAMS = 32;
    const beamLines: THREE.Line[] = [];
    const beamMats: THREE.LineBasicMaterial[] = [];
    const beamCoords: { y: number; z: number }[] = [];
    for (let i = 0; i < MAX_BEAMS; i++) {
      const ang = (i / MAX_BEAMS) * Math.PI * 2 + (i % 2) * 0.1;
      const rad = 0.25 + ((i * 7) % MAX_BEAMS) / MAX_BEAMS * 1.45;
      const y = Math.sin(ang) * rad;
      const z = Math.cos(ang) * rad;
      beamCoords.push({ y, z });
      const bGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-1.5, y, z),
        new THREE.Vector3(1.5, y, z),
      ]);
      const bMat = new THREE.LineBasicMaterial({
        color: i % 3 === 0 ? 0xfafafa : 0x10b981,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const bLine = new THREE.Line(bGeo, bMat);
      splitGroup.add(bLine);
      beamLines.push(bLine);
      beamMats.push(bMat);
    }

    // Center bottleneck collar ring emphasizing rank-k throat
    const throatMat = new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.0 });
    const throatRing = new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.03, 10, 64), throatMat);
    throatRing.rotation.y = Math.PI / 2;
    splitGroup.add(throatRing);

    // Two orbiting layer rings framing conv2 (emerald) and fc1 (white/silver)
    const ringDefs = [
      { id: 'conv2' as const, r: 3.15, tx: 1.15, tz: 0.28, color: 0x10b981 },
      { id: 'fc1' as const, r: 3.7, tx: 0.98, tz: -0.22, color: 0xe4e4e7 },
    ];
    const ringMats: Record<string, THREE.MeshBasicMaterial> = {};
    const pickTargets: THREE.Mesh[] = [];
    ringDefs.forEach((rd) => {
      const rm = new THREE.MeshBasicMaterial({ color: rd.color, transparent: true, opacity: 0.35 });
      ringMats[rd.id] = rm;
      const tor = new THREE.Mesh(new THREE.TorusGeometry(rd.r, 0.014, 12, 128), rm);
      tor.rotation.x = rd.tx;
      tor.rotation.z = rd.tz;
      root.add(tor);
      const hit = new THREE.Mesh(new THREE.TorusGeometry(rd.r, 0.28, 8, 48), new THREE.MeshBasicMaterial({ visible: false }));
      hit.rotation.x = rd.tx;
      hit.rotation.z = rd.tz;
      hit.userData = { layerId: rd.id };
      root.add(hit);
      pickTargets.push(hit);
    });

    // -------------------------------------------------------------------------
    // LEFT: Real 7×7 MNIST Digit Input Plane feeding curved beams into the Sphere
    // -------------------------------------------------------------------------
    const inputX = -5.85;
    const inputVoxels: THREE.Mesh[] = [];
    const inputAnchors: THREE.Vector3[] = [];
    const vGeo = new THREE.BoxGeometry(0.32, 0.32, 0.12);
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const y = (3 - r) * 0.42;
        const z = (c - 3) * 0.42;
        const on = ALL_DIGIT_PATTERNS[3][r][c] > 0;
        const box = new THREE.Mesh(vGeo, new THREE.MeshBasicMaterial({ color: on ? 0xfafafa : 0x27272a, transparent: true, opacity: on ? 0.92 : 0.38 }));
        box.position.set(inputX, y, z);
        root.add(box);
        inputVoxels.push(box);
        if ((r + c) % 2 === 0) inputAnchors.push(new THREE.Vector3(inputX + 0.1, y, z));
      }
    }
    const iFrame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(3.2, 3.2)), new THREE.LineBasicMaterial({ color: 0xa1a1aa, transparent: true, opacity: 0.45 }));
    iFrame.rotation.y = Math.PI / 2;
    iFrame.position.set(inputX, 0, 0);
    root.add(iFrame);

    // -------------------------------------------------------------------------
    // RIGHT: 10 Output Digit Nodes (0–9) lit by winning prediction!
    // -------------------------------------------------------------------------
    const outX = 5.85;
    const outAnchors: THREE.Vector3[] = [];
    const outMeshes: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }[] = [];
    const oGeo = new THREE.SphereGeometry(0.145, 20, 20);
    for (let d = 0; d < 10; d++) {
      const y = (4.5 - d) * 0.48;
      const p = new THREE.Vector3(outX, y, 0);
      outAnchors.push(p);
      const om = new THREE.MeshBasicMaterial({ color: 0x52525b });
      const s = new THREE.Mesh(oGeo, om);
      s.position.copy(p);
      root.add(s);
      outMeshes.push({ mesh: s, mat: om });
    }

    // Curved Neural Conduit Curves: Input -> Sphere -> Output
    const conduits: THREE.CubicBezierCurve3[] = [];
    const conduitLineMats: THREE.LineBasicMaterial[] = [];
    inputAnchors.slice(0, 18).forEach((p0, i) => {
      const ang = (i / 18) * Math.PI * 1.4 - Math.PI * 0.7;
      const pEnd = new THREE.Vector3(-GLOBE_R * 0.94, Math.sin(ang) * 1.4, Math.cos(ang) * 0.8);
      const c1 = new THREE.Vector3(-4.4, p0.y * 0.8, p0.z * 0.6);
      const c2 = new THREE.Vector3(-3.3, pEnd.y * 1.05, pEnd.z * 1.05);
      const curve = new THREE.CubicBezierCurve3(p0, c1, c2, pEnd);
      conduits.push(curve);
      const lm = new THREE.LineBasicMaterial({ color: 0xa1a1aa, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending });
      conduitLineMats.push(lm);
      root.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(18)), lm));
    });
    outAnchors.forEach((pEnd, d) => {
      const p0 = new THREE.Vector3(GLOBE_R * 0.94, (4.5 - d) * 0.22, Math.sin(d) * 0.6);
      const c1 = new THREE.Vector3(3.4, p0.y * 1.1, p0.z);
      const c2 = new THREE.Vector3(4.5, pEnd.y * 0.9, 0);
      const curve = new THREE.CubicBezierCurve3(p0, c1, c2, pEnd);
      conduits.push(curve);
      const lm = new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.26, blending: THREE.AdditiveBlending });
      conduitLineMats.push(lm);
      root.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(18)), lm));
    });

    // Traveling glowing signal particles flying Input -> Sphere -> Output
    const pCount = conduits.length * 2;
    const pPos = new Float32Array(pCount * 3);
    const pOff = new Float32Array(pCount);
    const pSpd = new Float32Array(pCount);
    for (let i = 0; i < pCount; i++) {
      pOff[i] = Math.random();
      pSpd[i] = 0.24 + Math.random() * 0.34;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({ color: 0x34d399, size: 0.16, transparent: true, opacity: 0.92, blending: THREE.AdditiveBlending, depthWrite: false });
    root.add(new THREE.Points(pGeo, pMat));

    const labelPos = {
      input: new THREE.Vector3(inputX, 2.05, 0),
      globe: new THREE.Vector3(0, GLOBE_R + 0.65, 0),
      output: new THREE.Vector3(outX, 2.75, 0),
    };

    let dragging = false, moved = 0, lx = 0, ly = 0;
    let rotY = -0.1, rotX = 0.1, targetRotY = -0.1, targetRotX = 0.1;
    let zoomDist = 13.8, targetZoomDist = 13.8;
    let smoothScroll = scrollRef.current ?? 0;
    let smoothRF = 1.0;
    let smoothSplit = 0.0;
    const pointer = new THREE.Vector2(0, 0), smoothPtr = new THREE.Vector2(0, 0);
    const raycaster = new THREE.Raycaster();

    const onDown = (e: PointerEvent) => { if (!interactive) return; dragging = true; moved = 0; lx = e.clientX; ly = e.clientY; };
    const onMove = (e: PointerEvent) => {
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      moved += Math.abs(dx) + Math.abs(dy);
      targetRotY += dx * 0.006;
      targetRotX = Math.max(-0.55, Math.min(0.55, targetRotX + dy * 0.005));
      lx = e.clientX; ly = e.clientY;
    };
    const onUp = (e: PointerEvent) => {
      dragging = false;
      if (moved < 8 && interactive) {
        const rect = renderer.domElement.getBoundingClientRect();
        const m = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
        raycaster.setFromCamera(m, camera);
        const hits = raycaster.intersectObjects(pickTargets, false);
        pulseRef.current = 1.0;
        if (hits.length > 0 && onSelectLayer) onSelectLayer(hits[0].object.userData.layerId as 'conv2' | 'fc1');
      }
    };
    const onWheel = (e: WheelEvent) => {
      if (typeof scrollRef.current === 'number' || !interactive) return;
      targetZoomDist = Math.max(8.0, Math.min(19.5, targetZoomDist + e.deltaY * 0.007));
    };

    const el = renderer.domElement;
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('wheel', onWheel, { passive: true });
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerup', onUp);

    const onResize = () => {
      if (!host) return;
      const nw = host.clientWidth, nh = host.clientHeight;
      if (!nw || !nh) return;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    };
    window.addEventListener('resize', onResize);

    const clock = new THREE.Clock();
    const tmp = new THREE.Vector3(), projVec = new THREE.Vector3();
    let raf = 0, tick = 0, lastDigit = -1;

    const toSph = (lat: number, lon: number, r: number, out: Float32Array, idx: number) => {
      const c = Math.cos(lat);
      out[idx] = r * c * Math.cos(lon);
      out[idx + 1] = r * Math.sin(lat);
      out[idx + 2] = r * c * Math.sin(lon);
    };

    const animate = () => {
      raf = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      smoothPtr.lerp(pointer, 0.05);

      // Update active digit pattern (either locked by user or auto-cycling)
      const chosenDigit = digitRef.current !== null ? digitRef.current : CYCLE_DIGITS[Math.floor(t / 4) % CYCLE_DIGITS.length];
      if (chosenDigit !== lastDigit) {
        lastDigit = chosenDigit;
        const pat = ALL_DIGIT_PATTERNS[chosenDigit] ?? ALL_DIGIT_PATTERNS[3];
        for (let r = 0; r < 7; r++) {
          for (let c = 0; c < 7; c++) {
            const on = pat[r][c] > 0;
            const mat = inputVoxels[r * 7 + c].material as THREE.MeshBasicMaterial;
            mat.color.setHex(on ? 0xfafafa : 0x27272a);
            mat.opacity = on ? 0.94 : 0.34;
          }
        }
      }
      outMeshes.forEach((o, i) => {
        const win = i === chosenDigit;
        o.mat.color.setHex(win ? 0x10b981 : 0x52525b);
        o.mesh.scale.setScalar(win ? 1.5 + Math.sin(t * 4) * 0.12 : 0.92);
      });

      if (pulseRef.current > 0.005) {
        pulseRef.current *= 0.968;
        pulseAngleRef.current += 0.095;
      } else pulseRef.current = 0;

      // Smooth compression factor & split-view transition
      const targetRF = resolveRankFactor(fieldRef.current, rankRef.current);
      smoothRF += (targetRF - smoothRF) * 0.07;
      smoothSplit += ((splitRef.current ? 1 : 0) - smoothSplit) * 0.08;

      const isRand = methodRef.current === 'Randomized SVD';
      const sphereOpacity = Math.max(0.06, 1.0 - smoothSplit * 0.92);

      // Sphere contracts visibly as rank drops; outer ghost wireframe stays at 1.0 to show savings
      const coreScale = 0.66 + 0.34 * smoothRF;
      globeGroup.scale.setScalar(coreScale);
      globeUniforms.uPulse.value = pulseRef.current;
      globeUniforms.uPulseAngle.value = pulseAngleRef.current;
      globeUniforms.uOpacity.value = sphereOpacity;
      atmoUniforms.uRankFactor.value = smoothRF;
      atmoUniforms.uPulse.value = pulseRef.current;
      atmoUniforms.uOpacity.value = sphereOpacity;
      streamMat.opacity = 0.85 * sphereOpacity;

      // Show original-capacity ghost wireframe shell whenever compressed
      const compressedAmt = Math.max(0, 1.0 - smoothRF);
      ghostMat.opacity = compressedAmt * 0.24 * (1.0 - smoothSplit * 0.55);
      ghostShell.rotation.y = t * 0.025;

      // Split A·B factorization disks + rank-k bottleneck beams
      const splitOffset = smoothSplit * 1.55;
      factorA.position.x = -splitOffset;
      factorB.position.x = splitOffset;
      const diskScale = 0.62 + 0.38 * Math.min(1, smoothRF + 0.15);
      factorA.scale.set(1, diskScale, diskScale);
      factorB.scale.set(1, diskScale, diskScale);
      factorA.rotation.x = t * 0.12;
      factorB.rotation.x = -t * 0.12;

      diskMatA.opacity = smoothSplit * 0.22;
      diskWireMatA.opacity = smoothSplit * 0.34;
      diskMatB.opacity = smoothSplit * 0.16;
      diskWireMatB.opacity = smoothSplit * 0.3;
      (rimA.material as THREE.MeshBasicMaterial).opacity = smoothSplit * 0.9;
      (rimB.material as THREE.MeshBasicMaterial).opacity = smoothSplit * 0.85;
      diskMatA.color.setHex(isRand ? 0xa1a1aa : 0x10b981);
      (rimA.material as THREE.MeshBasicMaterial).color.setHex(isRand ? 0xe4e4e7 : 0x10b981);

      const activeBeams = Math.max(3, Math.round(smoothRF * MAX_BEAMS));
      const throatRadius = 0.32 + 1.18 * smoothRF;
      throatRing.scale.setScalar(throatRadius);
      throatMat.opacity = smoothSplit * (0.55 + pulseRef.current * 0.35);
      throatMat.color.setHex(isRand ? 0xe4e4e7 : 0x10b981);

      for (let i = 0; i < MAX_BEAMS; i++) {
        const show = i < activeBeams;
        const bc = beamCoords[i];
        const bAttr = beamLines[i].geometry.getAttribute('position') as THREE.BufferAttribute;
        // Pinch beams slightly into the rank-k throat at center visually
        const rScale = 0.38 + 0.62 * smoothRF;
        bAttr.setXYZ(0, -splitOffset, bc.y * rScale, bc.z * rScale);
        bAttr.setXYZ(1, splitOffset, bc.y * rScale, bc.z * rScale);
        bAttr.needsUpdate = true;
        beamMats[i].opacity = show ? smoothSplit * (0.45 + pulseRef.current * 0.45) : 0;
        beamMats[i].color.setHex(isRand && i % 2 === 0 ? 0xfafafa : i % 3 === 0 ? 0xfafafa : 0x10b981);
      }

      // Flowing earth streamlines
      const sAttr = streamGeo.getAttribute('position') as THREE.BufferAttribute;
      const sArr = sAttr.array as Float32Array;
      const boost = 1.0 + pulseRef.current * 2.2;
      const jitter = isRand ? 0.06 : 0.0;
      for (let i = 0; i < STREAM_COUNT; i++) {
        if (sTier[i] > smoothRF + 0.04) {
          sArr[i * 6] = sArr[i * 6 + 1] = sArr[i * 6 + 2] = sArr[i * 6 + 3] = sArr[i * 6 + 4] = sArr[i * 6 + 5] = 0;
          continue;
        }
        const lat0 = sLat[i] + Math.sin(sLon[i] * 2.0 + sPh[i] + t * 0.25) * sAmp[i] * (0.35 + jitter);
        const lon0 = sLon[i];
        sLon[i] += sSpd[i] * boost;
        const tl = 0.07 + sSpd[i] * 22.0 + pulseRef.current * 0.08;
        toSph(lat0, lon0 - tl, GLOBE_R * 1.018, sArr, i * 6);
        toSph(lat0 + Math.cos(lon0 * 3 + sPh[i]) * 0.04, lon0, GLOBE_R * 1.024, sArr, i * 6 + 3);
      }
      sAttr.needsUpdate = true;
      globeMesh.rotation.y = t * 0.04;

      // Neural conduits visibility & forward-pass particles
      const cOn = conduitsRef.current;
      const baseAlpha = cOn ? 0.14 + 0.16 * smoothRF : 0.0;
      conduitLineMats.forEach((m, idx) => {
        m.opacity = idx < 18 ? baseAlpha * 0.85 : baseAlpha;
      });
      pMat.opacity = cOn ? 0.55 + 0.4 * smoothRF : 0.0;
      if (cOn) {
        const pAttr = pGeo.getAttribute('position') as THREE.BufferAttribute;
        for (let i = 0; i < pCount; i++) {
          const u = (t * pSpd[i] * boost + pOff[i]) % 1;
          conduits[i % conduits.length].getPoint(u, tmp);
          pAttr.setXYZ(i, tmp.x, tmp.y, tmp.z);
        }
        pAttr.needsUpdate = true;
      }

      if (ringMats.conv2) ringMats.conv2.opacity = selectedRef.current === 'conv2' ? 0.92 : 0.28;
      if (ringMats.fc1) ringMats.fc1.opacity = selectedRef.current === 'fc1' ? 0.92 : 0.28;

      rotY += (targetRotY - rotY) * 0.065;
      rotX += (targetRotX - rotX) * 0.065;
      zoomDist += (targetZoomDist - zoomDist) * 0.075;

      const sp = scrollRef.current;
      if (typeof sp === 'number') {
        smoothScroll += (sp - smoothScroll) * 0.055;
        const arc = Math.sin(smoothScroll * Math.PI);
        camera.position.x = Math.sin(smoothScroll * Math.PI * 1.5) * 1.8 + smoothPtr.x * 0.45;
        camera.position.y = 0.9 - arc * 0.45 + smoothPtr.y * 0.25;
        camera.position.z = 13.8 - arc * 3.8;
        camera.lookAt(0, 0, 0);
        root.rotation.y = smoothScroll * 0.52 - 0.1 + smoothPtr.x * 0.07;
        root.rotation.x = 0.1 + arc * 0.08;
      } else {
        camera.position.z = zoomDist;
        camera.position.x = smoothPtr.x * 0.35;
        camera.position.y = 0.85 + smoothPtr.y * 0.2;
        camera.lookAt(0, 0, 0);
        root.rotation.y = rotY + (autoRotRef.current ? Math.sin(t * 0.18) * 0.12 : 0);
        root.rotation.x = rotX;
      }

      renderer.render(scene, camera);

      tick++;
      if (showLabelsRef.current && tick % 2 === 0) {
        const cw = host.clientWidth, ch = host.clientHeight;
        const rk = rankRef.current;
        const rankStr = typeof rk === 'number' && rk < 64 ? `k = ${rk}` : rk === null || typeof rk === 'undefined' ? (fieldRef.current === 'full' ? 'Full' : fieldRef.current === 'rank20' ? 'k = 20' : 'k = 5') : 'Full';
        const centerTitle = splitRef.current ? `A = UₖΣₖ  ·  B = Vₖᵀ (${rankStr})` : rankStr === 'Full' ? 'Latent Manifold' : `Compressed Core (${rankStr})`;
        const centerSub = splitRef.current
          ? `${methodRef.current} · ${activeBeams} bottleneck modes`
          : rankStr === 'Full'
          ? 'conv2 + fc1 SVD'
          : 'Outer shell = original capacity';

        const dynamicAnchors = [
          { id: 'input', title: 'MNIST Input', sub: `Digit ${chosenDigit} · 28×28`, pos: labelPos.input },
          { id: 'globe', title: centerTitle, sub: centerSub, pos: labelPos.globe },
          { id: 'output', title: 'Output (0–9)', sub: `Predicted: ${chosenDigit}`, pos: labelPos.output },
        ];
        root.updateMatrixWorld();
        setTags(dynamicAnchors.map((la) => {
          projVec.copy(la.pos).applyMatrix4(root.matrixWorld).project(camera);
          return { id: la.id, title: la.title, sub: la.sub, x: (projVec.x * 0.5 + 0.5) * cw, y: (-projVec.y * 0.5 + 0.5) * ch, visible: projVec.z < 1 && projVec.z > -1 };
        }));
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(raf);
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('wheel', onWheel);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('resize', onResize);
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.Line || o instanceof THREE.LineSegments) {
          o.geometry?.dispose();
          const m = o.material;
          if (Array.isArray(m)) m.forEach((x) => x.dispose());
          else m?.dispose();
        }
      });
      renderer.dispose();
    };
  }, [interactive, onSelectLayer]);

  if (!supported) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-[#09090B] text-[#A1A1AA] text-sm">
        MNIST Input (28×28) → Latent Neural Manifold (conv2 + fc1) → Output (0–9)
      </div>
    );
  }

  return (
    <div className="relative w-full h-full overflow-hidden">
      <div ref={hostRef} className={`w-full h-full select-none ${interactive ? 'cursor-grab active:cursor-grabbing' : 'pointer-events-none'}`} />
      <div
        className={`pointer-events-none absolute inset-0 overflow-hidden hidden sm:block transition-opacity duration-500 ${
          showLabels ? 'opacity-100' : 'opacity-0'
        }`}
        aria-hidden={!showLabels}
      >
        {tags.map((lb) =>
          lb.visible ? (
            <div key={lb.id} style={{ transform: `translate(-50%, -100%) translate(${lb.x}px, ${lb.y}px)` }} className="absolute top-0 left-0 flex flex-col items-center">
              <span className="text-[11px] px-2.5 py-0.5 border border-[#10B981]/35 bg-[#09090B]/88 text-[#FAFAFA] whitespace-nowrap">
                {lb.title}
              </span>
              <span className="text-[9px] text-[#A1A1AA] mt-0.5 whitespace-nowrap">{lb.sub}</span>
            </div>
          ) : null
        )}
      </div>
    </div>
  );
}
