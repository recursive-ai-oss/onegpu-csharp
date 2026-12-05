import { dotnet } from './_framework/dotnet.js';
// The script comes from the WebGpu package's static web asset; registering it here is what a page that manages its own copy does.
import * as gpu from './_content/RecursiveAI.OneGpu.WebGpu/onegpu.js';

const log = document.getElementById('log');
// Hooks of the GPU-process crash test (tools/web/gpu-crash.mjs): the page says when its test is waiting, and whether a driver script is attached.
window.__crashEnabled = () => new URLSearchParams(location.search).has('crash');
// Canvas helpers of the swapchain tests.
window.__addCanvas = (id, w, h) => { const c = document.createElement('canvas'); c.id = id; c.width = w; c.height = h; document.body.appendChild(c); };
window.__preferredFormat = () => navigator.gpu.getPreferredCanvasFormat();
window.__lossTestReady = () => { window.__lossReady = true; };
try {
  const filter = new URLSearchParams(location.search).get('filter') || '';
  const runtime = await dotnet.withDiagnosticTracing(false).create();
  runtime.setModuleImports('onegpu', gpu);
  const config = runtime.getConfig();
  const exports = await runtime.getAssemblyExports(config.mainAssemblyName);
  const json = await exports.RecursiveAI.OneGpu.Vulkan.Tests.Runner.Run(filter);
  window.__result = json;
  const r = JSON.parse(json);
  log.textContent = `${r.adapter}: ${r.passed} passed, ${r.failed} failed, ${r.skipped} skipped`;
} catch (e) {
  window.__result = JSON.stringify({ fatal: String(e && e.stack || e) });
  log.textContent = 'fatal: ' + e;
}
