const fs = require("fs"), vm = require("vm"), assert = require("assert"), path = require("path");
const html = fs.readFileSync(process.argv[2], "utf8"), folder = path.dirname(process.argv[2]);
const early = "Content/early.txt", missing = () => new Response("no", { status: 404 });
const settings = {}, printed = [], fetched = [], logged = [], elements = {}, broken = { [early]: [missing], "Content/gone.txt": [missing],
	"Content/now.txt": Array(3).fill(() => { throw new TypeError("Failed to fetch"); }) };
const element = id => elements[id] ??= { id, style: {}, classList: { toggle() {} }, addEventListener() {}, focus() {}, click() {}, remove() {}, getContext: () => null };
const until = async (isDone, what) => {
	for (let tries = 0; !isDone(); tries++) {
		if (tries > 500) throw new Error("no " + what + ", fetched " + fetched + ", printed " + printed);
		await new Promise(done => setTimeout(done, 20));
	}
};
// a browser that still has an old copy gives it back unless it is told to ask the server
const answer = (url, options) => {
	const file = path.join(folder, decodeURIComponent(String(url).split("/").slice(String(url).startsWith("http") ? 3 : 0).join("/")));
	const name = path.relative(folder, file).replaceAll("\\", "/");
	fetched.push(name);
	if (name.startsWith("Content/") && options?.cache !== "no-cache") return new Response("old");
	if (broken[name]?.length) return broken[name].shift()();
	return fs.existsSync(file) ? new Response(fs.readFileSync(file), { headers: { "Content-Length": String(fs.statSync(file).size),
		"Content-Type": file.endsWith(".wasm") ? "application/wasm" : "text/plain" } }) : missing();
};
let clocked = 0;
const clock = { now() { clocked++; return performance.now(); }, timeOrigin: performance.timeOrigin, mark() {}, measure() {} };
const sandbox = { setTimeout, clearTimeout, setInterval, clearInterval, Response, TransformStream, AbortController, WebAssembly, TextDecoder, TextEncoder, URL, Blob, performance: clock, crypto, navigator,
	console: { log: text => printed.push(text), error: text => { printed.push(text); logged.push(text); }, warn: text => printed.push(text) },
	document: { body: { append() {} }, getElementById: element, addEventListener() {}, createElement: () => element("made"), querySelector: () => null },
	location: { pathname: "/Fun.html", protocol: "https:", href: "https://a.b/Fun.html" },
	addEventListener() {}, removeEventListener() {}, requestAnimationFrame: handle => setTimeout(handle, 5), fetch: async (url, options) => answer(url, options) };
sandbox.window = sandbox.self = sandbox;
const content = async Module => {
	const later = [...Module.strictLaterFiles], gone = later.at(-1);
	assert(!fs.existsSync(path.join(folder, "Content/Old/old.txt")), "a skipped file is in the output");
	assert(Module.contentReady("Content/now.txt"), "a first file is not there at the start");
	await until(() => Module.contentFailed(gone), "failure of " + gone);
	assert.deepStrictEqual(fetched.filter(file => later.includes(file)), [gone], "before the first frame only the file the program asked for is loaded");
	const [slow, busy, lost] = later;
	broken[slow] = [() => new Promise(done => setTimeout(() => done(new Response("slow")), 300))];
	broken[busy] = [() => new Response("no", { status: 503 }), () => { throw new TypeError("Failed to fetch"); }];
	broken[lost] = [() => new Response(new ReadableStream({ start: sender => { sender.enqueue(new Uint8Array(2)); sender.error(new TypeError("broken")); } }))];
	Module.firstFrameShown();
	assert(!Module.contentReady(lost) && !Module.contentReady(lost), lost + " is already there");
	assert(!later.some(file => file !== gone && Module.contentFailed(file)), "a file that is still loading has not failed");
	await until(() => fetched.filter(file => file === busy).length === 3 && Module.contentReady(busy), busy);
	assert.deepStrictEqual(fetched.filter(file => later.includes(file)), [gone, slow, lost, lost, busy, busy, busy]);
	for (const file of later)
		assert(Module.contentReady(file) === (file !== gone) && Module.contentFailed("./" + file) === (file === gone), "the state of " + file);
	assert(!element("status").textContent && element("overlay").style.display === "none", "the page covers the program");
	assert(logged.length === 2 && logged.every((line, at) => line.includes(at ? gone : early) && line.includes("404")), "the console got " + logged);
	assert(Module.contentFailed(early), early + " has failed");
	await until(() => printed.includes("gone is missing") && printed.includes("early is missing"), "missing files for the program");
};
const asked = async Module => {
	const lost = "Content/lost.png", stuck = "Content/never.jpg", count = (lines, text) => lines.filter(line => line.includes(text)).length;
	broken[lost] = Array(4).fill(() => new Response("no", { status: 503 }));
	await until(() => printed.includes("twice 42"), "end of the program");
	assert(!Module.contentReady(stuck) && !Module.contentFailed(stuck), "a file without an answer is still loading");
	for (const line of ["song twice", "nothing is missing", "unasked is missing"]) assert(printed.includes(line), "the program printed " + printed);
	assert(!Module.contentReady(lost) && !Module.contentReady(lost) && !Module.contentFailed(lost), lost + " is still loading");
	Module.firstFrameShown();
	await until(() => Module.contentFailed(lost), "failure of " + lost);
	assert(!Module.contentReady(lost), lost + " is there");
	const files = [...Module.strictAskedFiles, "Content/nothing.png"];
	assert.deepStrictEqual(fetched.filter(file => files.includes(file)), [stuck, "Content/Songs/one two.ogg", lost, lost, lost]);
	assert(count(logged, "NotAskedFor: ") === 1 && count(logged, "NotAskedFor: Content/unasked.png, call Window.IsContentReady first") === 1, "the console got " + logged);
	assert(count(logged, "Content/nothing.png, it is not in Content") === 1 && count(logged, lost) === 1, "the console got " + logged);
	assert(!element("status").textContent && element("overlay").style.display === "none", "the page covers the program");
};
(async () => {
	vm.createContext(sandbox);
	vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], sandbox);
	sandbox.Module.waitsForFirstFrame = true;
	Object.assign(settings, Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("STRICT_GC_") || name === "STRICT_HEAP" || name === "STRICT_RC_CHECK" || name === "STRICT_YOUNG")));
	sandbox.Module.preRun = [sandbox.Module.preRun ?? [], () => Object.assign(sandbox.ENV ?? {}, settings)].flat();
	vm.runInContext(fs.readFileSync(process.argv[2].replace(/html$/, "js"), "utf8"), sandbox);
	if (sandbox.Module.strictAskedFiles) broken["Content/never.jpg"] = [() => new Promise(() => {})];
	await until(() => printed.length > logged.length, "output");
	if (process.argv[3]) await until(() => element("status").textContent.includes(process.argv[3]), process.argv[3] + " on the page");
	else if (sandbox.Module.strictLaterFiles) await content(sandbox.Module);
	else if (sandbox.Module.strictAskedFiles) await asked(sandbox.Module);
	else assert(clocked < 3000 || Object.keys(settings).length, "the program asked " + clocked + " times for the time");
	console.log(printed.join("\n"));
	process.exit(0);
})().catch(error => { console.log("WebProgram failed: " + error.message); process.exit(1); });
