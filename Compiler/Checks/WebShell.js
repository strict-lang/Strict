const fs = require("fs"), vm = require("vm"), assert = require("assert");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const settled = () => new Promise(done => setTimeout(done, 20));
const bytes = count => new Uint8Array(count);
const page = (answers = {}, context = {}) => {
	const elements = {}, listeners = {};
	const element = id => elements[id] ??= { id, style: {}, classList: { toggle: (name, isOn) => elements[id][name] = isOn },
		addEventListener() {}, focus() {}, getContext: () => context };
	const window = { addEventListener: (type, handle) => (listeners[type] ??= []).push(handle),
		fetch: async url => { if (!answers[url]) throw new TypeError("Failed to fetch"); return answers[url](); } };
	const sandbox = { window, console, setTimeout, Response, TransformStream, WebAssembly,
		document: { getElementById: element, addEventListener() {}, fullscreenEnabled: true },
		location: { pathname: "/games/Fun.html", protocol: "https:" } };
	vm.runInNewContext(script, sandbox);
	const send = (type, event) => (listeners[type] || []).forEach(handle => handle(event));
	return { Module: sandbox.Module, window, send, overlay: element("overlay"), bar: element("bar"), status: element("status"),
		canvas: element("canvas"), isHidden: () => element("overlay").style.display === "none", text: () => element("status").textContent || "" };
};
const sized = length => {
	let sender;
	const stream = new ReadableStream({ start: controller => { sender = controller; } });
	return { sender, answer: () => new Response(stream, { headers: { "Content-Length": String(length) } }) };
};
const cases = {
	"hides when the program starts": async () => {
		const shown = page();
		assert(!shown.isHidden());
		shown.Module.onRuntimeInitialized();
		assert(shown.isHidden() && shown.text() === "");
	},
	"waits for the first frame": async () => {
		const shown = page();
		shown.Module.waitsForFirstFrame = true;
		shown.Module.onRuntimeInitialized();
		assert(!shown.isHidden());
		shown.Module.firstFrameShown();
		assert(shown.isHidden());
	},
	"hides when the program ends without a frame": async () => {
		const shown = page();
		shown.Module.waitsForFirstFrame = true;
		shown.Module.onRuntimeInitialized();
		shown.Module.onExit(0);
		assert(shown.isHidden());
	},
	"shows the part of all downloads": async () => {
		const wasm = sized(150), shown = page({ "Fun.wasm": wasm.answer,
			"Content/a%20b.txt": () => new Response(bytes(50), { headers: { "Content-Length": "50" } }) });
		shown.Module.strictContentFiles = ["Content/a b.txt"];
		const read = shown.window.fetch("Fun.wasm").then(response => response.arrayBuffer());
		await settled();
		assert.strictEqual(shown.bar.style.width, "25%");
		wasm.sender.enqueue(bytes(50));
		await settled();
		assert.strictEqual(shown.bar.style.width, "50%");
		wasm.sender.enqueue(bytes(100));
		wasm.sender.close();
		assert.strictEqual((await read).byteLength, 150);
		assert.strictEqual(shown.bar.style.width, "100%");
		const content = await shown.window.fetch("Content/a%20b.txt");
		assert(content.ok && (await content.arrayBuffer()).byteLength === 50);
	},
	"shows the size without a length": async () => {
		const shown = page({ "Fun.wasm": () => new Response(new Blob([bytes(2500000)]).stream()) });
		await (await shown.window.fetch("Fun.wasm")).arrayBuffer();
		assert.strictEqual(shown.text(), "2.5 MB");
		assert(shown.bar.unmeasured && !/%/.test(shown.text()));
	},
	"names a file the server does not have": async () => {
		const shown = page({ "Fun.wasm": () => new Response("no", { status: 404 }) });
		await shown.window.fetch("Fun.wasm");
		assert.match(shown.text(), /Fun\.wasm.*404/);
		shown.Module.onAbort("both async and sync fetching of the wasm failed");
		shown.Module.onRuntimeInitialized();
		assert(!shown.isHidden() && /404/.test(shown.text()));
	},
	"names a file when the server is gone": async () => {
		const shown = page();
		await assert.rejects(shown.window.fetch("Fun.wasm"));
		assert.match(shown.text(), /Fun\.wasm/);
	},
	"names a script that did not load": async () => {
		const shown = page();
		shown.send("error", { target: { tagName: "SCRIPT", src: "https://a.b/Fun.js" } });
		assert.match(shown.text(), /Fun\.js/);
	},
	"tells that the start failed": async () => {
		const shown = page();
		shown.send("unhandledrejection", { reason: new Error("bad start") });
		assert.match(shown.text(), /bad start/);
		const running = page();
		running.Module.onRuntimeInitialized();
		running.send("unhandledrejection", { reason: new Error("play() was refused") });
		assert(running.isHidden());
		running.send("unhandledrejection", { reason: new WebAssembly.RuntimeError("unreachable") });
		assert.match(running.text(), /unreachable/);
	},
	"asks for WebGL2 only when the program does": async () => {
		const shown = page({}, null);
		shown.Module.onRuntimeInitialized();
		assert(shown.isHidden() && shown.text() === "");
		assert.strictEqual(shown.canvas.getContext("webgl2", {}), null);
		assert(!shown.isHidden() && /WebGL2/.test(shown.text()));
		const able = page();
		assert(able.canvas.getContext("webgl2") && able.text() === "");
	},
	"keeps the first message": async () => {
		const shown = page();
		shown.Module.onAbort("out of memory");
		shown.Module.onExit(1);
		assert.match(shown.text(), /out of memory/);
	}
};
(async () => {
	let failures = 0;
	for (const [name, check] of Object.entries(cases))
		await check().catch(error => { failures++; console.log("The loading page never " + name + ": " + error.message); });
	console.log(failures ? failures + " of " + Object.keys(cases).length + " page checks failed" : "page ready");
	process.exit(failures);
})();
