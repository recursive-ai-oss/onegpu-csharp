// A page script for run-page.mjs (--script): kills the browser's GPU process while the device-loss test waits for it.
//   node run-page.mjs --root <published wwwroot> --path "/index.html?filter=GpuProcessCrash&crash=1" --script gpu-crash.mjs
// The page calls window.__lossTestReady() once its test holds a device and a handler; this script then sends Browser.crashGpuProcess
// (the browser's own test command, a black-box way to lose every device) and returns the runner's report.
export default async function ({ evalJs, browserSend, sleep }) {
  for (let i = 0; i < 600; i++) {
    if (await evalJs('window.__lossReady === true').catch(() => false)) break;
    await sleep(200);
  }
  if (!(await evalJs('window.__lossReady === true').catch(() => false))) return { fatal: 'the test never became ready' };
  // The browser may take its connection down with the process it crashes, so the command's reply is not waited for.
  const reply = await Promise.race([browserSend('Browser.crashGpuProcess'), sleep(3000).then(() => ({}))]);
  if (reply.error) return { fatal: 'Browser.crashGpuProcess failed: ' + JSON.stringify(reply.error) };
  for (let i = 0; i < 600; i++) {
    const json = await evalJs('window.__result').catch(() => undefined);
    if (json) return JSON.parse(json);
    await sleep(200);
  }
  return { fatal: 'no report after the GPU process was crashed' };
}
