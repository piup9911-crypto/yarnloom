import * as THREE from "three";

export interface YarnTextureSet {
  albedoMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
}

/**
 * Bright, cozy combed-wool / milk-cotton 4-ply yarn textures.
 * High albedo floor (236..255) ensures cream/ivory yarns stay luminous & milky
 * rather than turning muddy khaki under PBR tone-mapping.
 */
export function createYarnTextures(): YarnTextureSet {
  const size = 256;

  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext("2d")!;

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext("2d")!;

  const roughCanvas = document.createElement("canvas");
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext("2d")!;

  const aImg = aCtx.createImageData(size, size);
  const bImg = bCtx.createImageData(size, size);
  const rImg = rCtx.createImageData(size, size);

  const hash = (x: number, y: number): number => {
    const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
    return n - Math.floor(n);
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Crisp 4-ply combed milk-cotton helical twist with tactile micro-fiber grain
      const phase = (u * 3.0 + v * 4.0) * Math.PI * 2;
      const plyWave = 0.5 + 0.5 * Math.sin(phase);
      const ridge = Math.pow(plyWave, 0.62);
      const valleyDip = Math.pow(1 - plyWave, 2.2);

      const fiberPhase = (u * 18.0 + v * 26.0) * Math.PI * 2;
      const fiber = 0.5 + 0.5 * Math.sin(fiberPhase);
      const softGrain = (hash(x, y) - 0.5) * 0.06;

      // Bright luminous cotton crests (254) with soft natural shadow grooves in ply valleys (210)
      const albedoVal = Math.max(
        204,
        Math.min(255, Math.round(252 - valleyDip * 40 + (fiber - 0.5) * 8 + softGrain * 18))
      );

      const bumpVal = Math.max(
        18,
        Math.min(255, Math.round(35 + ridge * 200 + fiber * 18 + softGrain * 16))
      );

      const roughVal = Math.max(
        210,
        Math.min(252, Math.round(244 - ridge * 22 + softGrain * 12))
      );

      const idx = (y * size + x) * 4;
      aImg.data[idx] = albedoVal;
      aImg.data[idx + 1] = albedoVal;
      aImg.data[idx + 2] = Math.max(230, albedoVal - 1);
      aImg.data[idx + 3] = 255;

      bImg.data[idx] = bumpVal;
      bImg.data[idx + 1] = bumpVal;
      bImg.data[idx + 2] = bumpVal;
      bImg.data[idx + 3] = 255;

      rImg.data[idx] = roughVal;
      rImg.data[idx + 1] = roughVal;
      rImg.data[idx + 2] = roughVal;
      rImg.data[idx + 3] = 255;
    }
  }

  aCtx.putImageData(aImg, 0, 0);
  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const setupTex = (canvas: HTMLCanvasElement, isColor: boolean): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.0, 1.0);
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  const albedoMap = setupTex(albedoCanvas, true);
  const bumpMap = setupTex(bumpCanvas, false);
  const roughnessMap = setupTex(roughCanvas, false);

  return {
    albedoMap,
    bumpMap,
    roughnessMap,
    dispose: () => {
      albedoMap.dispose();
      bumpMap.dispose();
      roughnessMap.dispose();
    }
  };
}
