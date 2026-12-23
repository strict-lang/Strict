const fs = require("fs"), vm = require("vm"), assert = require("assert");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const settled = () => new Promise(done => setTimeout(done, 20));
const bytes = count => new Uint8Array(count);
// speed 100 lets the clock of the page run 100 times faster, 10 seconds without data are 100 ms
const page = (answers = {}, context = {}, speed = 0) => {
	const elements = {}, listeners = {};
	const element = id => elements[id] ??= { id, style: {}, classList: { toggle: (name, isOn) => elements[id][name] = isOn },
		addEventListener() {}, focus() {}, getContext: () => context };
	const window = { addEventListener: (type, handle) => (listeners[type] ??= []).push(handle),
		fetch: async (url, options) => { if (!answers[url]) throw new TypeError("Failed to fetch"); return Promise.race([answers[url](),
			new Promise((_, refused) => options?.signal?.addEventListener("abort", () => refused(options.signal.reason)))]); } };
	const sandbox = { window, console: { log() {}, error() {} }, setTimeout: (action, wait) => setTimeout(action, speed ? wait / speed : 0),
		setInterval: (action, wait) => setInterval(action, speed ? wait / speed : wait), clearInterval, AbortController,
		Date: { now: () => Date.now() * (speed || 1) }, Response, TransformStream, WebAssembly,
		document: { getElementById: element, addEventListener() {}, fullscreenEnabled: true },
		location: { pathname: "/games/Fun.html", protocol: "https:", reload() { elements.isLoadedAgain = true; } } };
	vm.runInNewContext(script, sandbox);
	const send = (type, event) => (listeners[type] || []).forEach(handle => handle(event));
	return { Module: sandbox.Module, window, send, overlay: element("overlay"), bar: element("bar"), status: element("status"),
		canvas: element("canvas"), again: element("again"), isLoadedAgain: () => elements.isLoadedAgain === true, isHidden: () => element("overlay").style.display === "none", text: () => element("status").textContent || "" };
};
const sized = length => {
	let sender;
	const stream = new ReadableStream({ start: controller => { sender = controller; } });
	return { sender, answer: () => new Response(stream, { headers: { "Content-Length": String(length) } }) };
};
const gated = count => {
	const names = Array.from({ length: count }, (_, index) => "Content/" + index + ".txt"), open = [], started = [], answers = {};
	for (const name of names)
		answers[name] = () => new Promise(done => { started.push(name); open.push(() => done(new Response(bytes(1), { headers: { "Content-Length": "1" } }))); });
	answers["Fun.wasm"] = () => new Response(bytes(1), { headers: { "Content-Length": "1" } });
	const shown = page(answers);
	shown.Module.strictContentFiles = names;
	return { names, open, started, shown };
};
const failing = (name, times, answer) => {
	let asked = 0;
	return page({ [name]: () => { if (asked++ < times) return answer(); return new Response(bytes(3)); } });
};
const cases = {
	"limits the downloads at one time": async () => {
		const { names, open, started, shown } = gated(200);
		await (await shown.window.fetch("Fun.wasm")).arrayBuffer();
		await settled();
		const most = open.length;
		assert(most >= 24 && most <= 64, most + " downloads at once");
		assert(parseFloat(shown.bar.style.width) < 50, "the bar is at " + shown.bar.style.width);
		const reads = names.map(name => shown.window.fetch(name));
		for (let done = 0; done < names.length; done++) {
			await settled();
			assert(open.length <= most);
			open.shift()();
		}
		assert((await Promise.all(reads)).every(response => response.ok) && started.length === names.length);
		assert.strictEqual(shown.bar.style.width, "100%");
	},
	"takes the file the program asks for first": async () => {
		const { names, open, started, shown } = gated(200);
		await shown.window.fetch("Fun.wasm");
		shown.window.fetch(names[90]);
		await settled();
		open.shift()();
		await settled();
		assert.strictEqual(started.at(-1), names[90]);
	},
	"tries a failed download again": async () => {
		for (const answer of [() => { throw new TypeError("gone"); }, () => new Response("no", { status: 503 }),
			() => new Response(new ReadableStream({ start: sender => { sender.enqueue(bytes(2)); sender.error(new TypeError("broken")); } }))]) {
			const shown = failing("Content/a.txt", 2, answer);
			shown.Module.strictContentFiles = ["Content/a.txt"];
			await shown.window.fetch("Fun.wasm").catch(() => {});
			const read = await shown.window.fetch("Content/a.txt");
			assert.strictEqual((await read.arrayBuffer()).byteLength, 3);
		}
		const broken = failing("Fun.wasm", 5, () => new Response("no", { status: 503 }));
		await broken.window.fetch("Fun.wasm");
		assert.match(broken.text(), /Fun\.wasm.*503/);
	},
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
	"starts without a content file": async () => {
		for (const answer of [() => new Response("no", { status: 404 }), () => { throw new TypeError("gone"); }]) {
			const shown = page({ "Fun.wasm": () => new Response(bytes(1)), "Content/a.txt": answer });
			shown.Module.strictContentFiles = ["Content/a.txt"];
			await shown.window.fetch("Fun.wasm");
			const read = await shown.window.fetch("Content/a.txt").catch(() => undefined);
			shown.Module.onRuntimeInitialized();
			assert(!read?.ok && shown.isHidden() && shown.text() === "", "the page tells " + shown.text());
		}
	},
	"runs on without a file the program asked for": async () => {
		for (const list of ["strictAskedFiles", "strictLaterFiles"]) {
			let asked = 0;
			const shown = page({ "Fun.wasm": () => new Response(bytes(1), { headers: { "Content-Length": "1" } }),
				"Content/a%20b.png": () => { asked++; return new Response("no", { status: 503 }); } });
			shown.Module.waitsForFirstFrame = true;
			shown.Module[list] = ["Content/a b.png"];
			await (await shown.window.fetch("Fun.wasm")).arrayBuffer();
			shown.Module.onRuntimeInitialized();
			const read = await shown.window.fetch("Content/a%20b.png");
			assert(!read.ok && asked === 1 && shown.text() === "" && shown.bar.style.width === "100%", "the page tells " + shown.text());
		}
	},
	"names a file when the server is gone": async () => {
		const shown = page();
		await assert.rejects(shown.window.fetch("Fun.wasm"));
		assert.match(shown.text(), /Fun\.wasm/);
	},
	"starts without a content file that never answers": async () => {
		let asked = 0;
		const shown = page({ "Fun.wasm": () => new Response(bytes(1)), "Content/a.txt": () => { asked++; return new Promise(() => {}); } }, {}, 100);
		shown.Module.strictContentFiles = ["Content/a.txt"];
		await (await shown.window.fetch("Fun.wasm")).arrayBuffer();
		const read = assert.rejects(shown.window.fetch("Content/a.txt"));
		await new Promise(done => setTimeout(done, 70));
		assert.match(shown.text(), /slow to answer/);
		await read;
		await assert.rejects(shown.window.fetch("Content/a.txt"), /does not answer/);
		assert.strictEqual(asked, 3);
		shown.Module.onRuntimeInitialized();
		assert(shown.isHidden() && shown.text() === "" && shown.again.style.display !== "block");
	},
	"answers a missing content file the same each time": async () => {
		const shown = page({ "Fun.wasm": () => new Response(bytes(1)), "Content/a.txt": () => new Response("", { status: 404 }) });
		shown.Module.strictContentFiles = ["Content/a.txt"];
		await (await shown.window.fetch("Fun.wasm")).arrayBuffer();
		assert.strictEqual((await shown.window.fetch("Content/a.txt")).status, 404);
		assert.strictEqual((await shown.window.fetch("Content/a.txt")).status, 404);
	},
	"waits while other files still get data": async () => {
		let asked = 0;
		const wasm = sized(300), shown = page({ "Fun.wasm": wasm.answer,
			"Content/a.txt": () => { asked++; return new Promise(done => setTimeout(() => done(new Response(bytes(2))), 250)); } }, {}, 100);
		shown.Module.strictContentFiles = ["Content/a.txt"];
		const program = shown.window.fetch("Fun.wasm").then(response => response.arrayBuffer());
		const read = shown.window.fetch("Content/a.txt");
		for (let sent = 0; sent < 6; sent++) {
			await new Promise(done => setTimeout(done, 50));
			wasm.sender.enqueue(bytes(50));
		}
		wasm.sender.close();
		assert((await read).ok && (await program).byteLength === 300 && asked === 1, asked + " tries");
	},
	"offers to try again when the program never answers": async () => {
		const shown = page({ "Fun.wasm": () => new Promise(() => {}) }, {}, 100);
		await assert.rejects(shown.window.fetch("Fun.wasm"));
		assert.match(shown.text(), /Fun\.wasm.*does not answer/);
		assert.strictEqual(shown.again.style.display, "block");
		shown.again.onclick();
		assert(shown.isLoadedAgain());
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
	"names the error that ended the program": async () => {
		const shown = page();
		shown.Module.printErr("a note");
		shown.Module.print("Error: FileNotFound: Content/a.txt\n\tat Fun.Run in Fun.strict:line 3");
		shown.Module.onExit(1);
		assert.strictEqual(shown.text(), "Error: FileNotFound: Content/a.txt");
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
