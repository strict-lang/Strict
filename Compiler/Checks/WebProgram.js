const fs = require("fs"), vm = require("vm"), assert = require("assert"), path = require("path");
const html = fs.readFileSync(process.argv[2], "utf8"), folder = path.dirname(process.argv[2]);
const early = "Content/early.txt", missing = () => new Response("no", { status: 404 });
const printed = [], fetched = [], logged = [], elements = {}, broken = { [early]: [missing] };
const element = id => elements[id] ??= { id, style: {}, classList: { toggle() {} }, addEventListener() {}, focus() {}, click() {}, remove() {}, getContext: () => null };
const until = async (isDone, what) => {
	for (let tries = 0; !isDone(); tries++) {
		if (tries > 500) throw new Error("no " + what + ", fetched " + fetched + ", printed " + printed);
		await new Promise(done => setTimeout(done, 20));
	}
};
const answer = url => {
	const file = path.join(folder, decodeURIComponent(String(url).split("/").slice(String(url).startsWith("http") ? 3 : 0).join("/")));
	const name = path.relative(folder, file).replaceAll("\\", "/");
	fetched.push(name);
	if (broken[name]?.length) return broken[name].shift()();
	return fs.existsSync(file) ? new Response(fs.readFileSync(file), { headers: { "Content-Length": String(fs.statSync(file).size),
		"Content-Type": file.endsWith(".wasm") ? "application/wasm" : "text/plain" } }) : missing();
};
const sandbox = { setTimeout, clearTimeout, Response, TransformStream, AbortController, WebAssembly, TextDecoder, TextEncoder, URL, Blob, performance, crypto, navigator,
	console: { log: text => printed.push(text), error: text => { printed.push(text); logged.push(text); }, warn: text => printed.push(text) },
	document: { body: { append() {} }, getElementById: element, addEventListener() {}, createElement: () => element("made"), querySelector: () => null },
	location: { pathname: "/Fun.html", protocol: "https:", href: "https://a.b/Fun.html" },
	addEventListener() {}, removeEventListener() {}, requestAnimationFrame: handle => setTimeout(handle, 5), fetch: async url => answer(url) };
sandbox.window = sandbox.self = sandbox;
const content = async Module => {
	const later = [...Module.strictLaterFiles], gone = later.at(-1);
	assert(!fs.existsSync(path.join(folder, "Content/Old/old.txt")), "a skipped file is in the output");
	assert(Module.contentReady("Content/now.txt") && !Module.contentReady(later[0]), "only the first files are there at the start");
	assert(!fetched.some(file => later.includes(file)), "a later file was loaded before the first frame");
	const [slow, busy, lost] = later;
	fs.unlinkSync(path.join(folder, gone));
	broken[slow] = [() => new Promise(done => setTimeout(() => done(new Response("slow")), 300))];
	broken[busy] = [() => new Response("no", { status: 503 }), () => { throw new TypeError("Failed to fetch"); }];
	broken[lost] = [() => new Response(new ReadableStream({ start: sender => { sender.enqueue(new Uint8Array(2)); sender.error(new TypeError("broken")); } }))];
	Module.firstFrameShown();
	assert(!later.some(file => Module.contentFailed(file)), "a file that is still loading has not failed");
	await until(() => Module.contentFailed(gone), "failure of " + gone);
	assert.deepStrictEqual(fetched.filter(file => later.includes(file)), [slow, busy, busy, busy, lost, lost, gone]);
	for (const file of later)
		assert(Module.contentReady(file) === (file !== gone) && Module.contentFailed("./" + file) === (file === gone), "the state of " + file);
	assert(!element("status").textContent && element("overlay").style.display === "none", "the page covers the program");
	assert(logged.length === 2 && logged.every((line, at) => line.includes(at ? gone : early) && line.includes("404")), "the console got " + logged);
	assert(Module.contentFailed(early), early + " has failed");
	await until(() => printed.includes("gone is missing") && printed.includes("early is missing"), "missing files for the program");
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
