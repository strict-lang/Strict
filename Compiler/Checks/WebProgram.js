const fs = require("fs"), vm = require("vm"), assert = require("assert"), path = require("path");
const html = fs.readFileSync(process.argv[2], "utf8"), folder = path.dirname(process.argv[2]);
const printed = [], fetched = [], elements = {};
const element = id => elements[id] ??= { id, style: {}, classList: { toggle() {} }, addEventListener() {}, focus() {}, click() {}, remove() {}, getContext: () => null };
const until = async (isDone, what) => {
	for (let tries = 0; !isDone(); tries++) {
		if (tries > 500) throw new Error("no " + what + ", fetched " + fetched + ", printed " + printed);
		await new Promise(done => setTimeout(done, 20));
	}
};
const answer = url => {
	const file = path.join(folder, decodeURIComponent(String(url).split("/").slice(String(url).startsWith("http") ? 3 : 0).join("/")));
	fetched.push(path.relative(folder, file).replaceAll("\\", "/"));
	return fs.existsSync(file) ? new Response(fs.readFileSync(file), { headers: { "Content-Length": String(fs.statSync(file).size),
		"Content-Type": file.endsWith(".wasm") ? "application/wasm" : "text/plain" } }) : new Response("no", { status: 404 });
};
const sandbox = { setTimeout, clearTimeout, Response, TransformStream, WebAssembly, TextDecoder, TextEncoder, URL, Blob, performance, crypto, navigator,
	console: { log: text => printed.push(text), error: text => printed.push(text), warn: text => printed.push(text) },
	document: { body: { append() {} }, getElementById: element, addEventListener() {}, createElement: () => element("made"), querySelector: () => null },
	location: { pathname: "/Fun.html", protocol: "https:", href: "https://a.b/Fun.html" },
	addEventListener() {}, removeEventListener() {}, requestAnimationFrame: handle => setTimeout(handle, 5), fetch: async url => answer(url) };
sandbox.window = sandbox.self = sandbox;
const content = async Module => {
	const later = [...Module.strictLaterFiles], gone = later.at(-1);
	assert(!fs.existsSync(path.join(folder, "Content/Old/old.txt")), "a skipped file is in the output");
	assert(Module.contentReady("Content/now.txt") && !Module.contentReady(later[0]), "only the first files are there at the start");
	assert(!fetched.some(file => later.includes(file)), "a later file was loaded before the first frame");
	fs.unlinkSync(path.join(folder, gone));
	Module.firstFrameShown();
	await until(() => fetched.includes(gone) && element("status").textContent, "message for " + gone);
	assert.deepStrictEqual(fetched.filter(file => later.includes(file)), later);
	assert(later.slice(0, -1).every(file => Module.contentReady(file)) && !Module.contentReady(gone), "later files are there");
	assert.match(element("status").textContent, new RegExp(gone + ".*404"));
};
(async () => {
	vm.createContext(sandbox);
	vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], sandbox);
	sandbox.Module.waitsForFirstFrame = true;
	vm.runInContext(fs.readFileSync(process.argv[2].replace(/html$/, "js"), "utf8"), sandbox);
	await until(() => printed.length, "output");
	if (process.argv[3]) await until(() => element("status").textContent.includes(process.argv[3]), process.argv[3] + " on the page");
	else if (sandbox.Module.strictLaterFiles) await content(sandbox.Module);
	console.log(printed.join("\n"));
	process.exit(0);
})().catch(error => { console.log("WebProgram failed: " + error.message); process.exit(1); });
