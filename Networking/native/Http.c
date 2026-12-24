/* HTTP and HTTPS requests: method, url, body and request header lines ("Name: value", one per line) give one text,
   "<status>\n<header lines, each ending in \n>\n<body>" (Http.Response reads it). Windows uses WinHTTP, Linux and
   macOS libcurl (loaded when first used), the web a synchronous XMLHttpRequest; the OS or curl checks certificates.
   Bodies are texts: their bytes (UTF-8) pass through unchanged. Failures: InvalidHttpUrl, HttpResponseTooLarge (more
   than maximum bytes) and HttpFailed with what the platform reported.
   Redirects are followed (10 at most), but the caller's header lines are for the server of the url: once a redirect
   leaves its scheme, host or port only harmless lines go along (carried below), so a key is safe under any name, also
   when a later redirect leads back. A redirect from https to http is not followed, its response is the result. The
   seconds count for the whole chain. The browser follows redirects itself: current ones drop Authorization on the way
   to another origin and take no Cookie line from a script. */
#define _CRT_SECURE_NO_WARNINGS
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "strict.h"

static _Thread_local char* returned;

static const char* text_of(double value)
{
	const char* text = strict_text(value);
	return text ? text : "";
}

/* the name of the Error is copied right after the call like a text result, so it is kept and freed like one */
static double failed(const char* format, ...)
{
	char* name = malloc(320);
	if (!name)
		return strict_fail("HttpFailed");
	va_list arguments;
	va_start(arguments, format);
	vsnprintf(name, 320, format, arguments);
	va_end(arguments);
	free(returned);
	returned = name;
	return strict_fail(name);
}

static int valid_url(const char* url)
{
	size_t scheme = strncmp(url, "https://", 8) == 0 ? 8 : strncmp(url, "http://", 7) == 0 ? 7 : 0;
	return scheme && url[scheme] && url[scheme] != '/' && url[scheme] != '?' && url[scheme] != ':';
}

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

/* the browser decides about timeouts, proxies and cross origin requests itself; the script must not contain escapes
   like \n, Emscripten turns them into the characters before the script is parsed */
EM_JS_DEPS(http, "$stringToNewUTF8,$UTF8ToString");
EM_JS(char*, http_requested, (const char* method, const char* url, const char* body, const char* lines), {
	try
	{
		var newline = String.fromCharCode(10);
		var request = new XMLHttpRequest();
		request.open(UTF8ToString(method), UTF8ToString(url), false);
		UTF8ToString(lines).split(newline).forEach(function(line)
		{
			var colon = line.indexOf(":");
			if (colon > 0)
				request.setRequestHeader(line.substring(0, colon).trim(), line.substring(colon + 1).trim());
		});
		var content = UTF8ToString(body);
		request.send(content.length ? content : null);
		var received = request.getAllResponseHeaders().split(String.fromCharCode(13)).join("");
		return stringToNewUTF8(request.status + newline + received + newline + request.responseText);
	}
	catch (error)
	{
		return stringToNewUTF8("!" + error);
	}
});

static double requested(const char* method, const char* url, const char* body, const char* lines, double seconds,
	double maximum)
{
	char* text = http_requested(method, url, body, lines);
	if (!text)
		return strict_fail("NotEnoughMemory");
	if (text[0] == '!')
	{
		double result = failed("HttpFailed (%s)", text + 1);
		free(text);
		return result;
	}
	char* separator = strstr(text, "\n\n");
	if (separator && strlen(separator + 2) > (size_t)maximum)
	{
		free(text);
		return strict_fail("HttpResponseTooLarge");
	}
	free(returned);
	returned = text;
	return strict_text_result(text);
}

#else

typedef struct
{
	char* data;
	size_t used;
	size_t capacity;
	size_t maximum;
	int exceeded;
} collected;

static int appended(collected* target, const char* data, size_t size)
{
	if (size > target->maximum - target->used)
	{
		target->exceeded = 1;
		return 0;
	}
	if (target->used + size + 1 > target->capacity)
	{
		size_t capacity = (target->used + size + 1) * 2;
		char* grown = realloc(target->data, capacity);
		if (!grown)
			return 0;
		target->data = grown;
		target->capacity = capacity;
	}
	memcpy(target->data + target->used, data, size);
	target->used += size;
	target->data[target->used] = 0;
	return 1;
}

static double responded(long status, const collected* headers, const collected* content)
{
	size_t size = 32 + headers->used + content->used;
	char* text = malloc(size);
	if (!text)
		return strict_fail("NotEnoughMemory");
	size_t written = (size_t)snprintf(text, size, "%ld\n", status);
	if (headers->used)
		memcpy(text + written, headers->data, headers->used);
	written += headers->used;
	text[written++] = '\n';
	if (content->used)
		memcpy(text + written, content->data, content->used);
	text[written + content->used] = 0;
	free(returned);
	returned = text;
	return strict_text_result(text);
}

/* 1 when the name of a header line is the given one, which is written in small letters */
static int named(const char* name, size_t length, const char* lowered)
{
	size_t at = 0;
	while (at < length && lowered[at] == tolower((unsigned char)name[at]))
		at++;
	return at == length && !lowered[at];
}

/* The caller's header lines that go along when a redirect leaves the server of the url: what is asked for and, when a
   body goes along, what describes it. Every other line stays behind */
static int carried(const char* name, size_t length, int withBody)
{
	static const char* const harmless[] = { "accept", "accept-language", "user-agent", "range", "if-range",
		"if-none-match", "if-modified-since", "content-type", "content-encoding", "content-language" };
	for (size_t index = 0; index < (withBody ? 10u : 7u); index++)
		if (named(name, length, harmless[index]))
			return 1;
	return 0;
}

/* 1 when the request after a redirect is sent again as it was, with its body: 307 and 308 repeat it, 303 asks with
   GET (a HEAD stays one) and after 301 and 302 a POST becomes a GET. WinHTTP does the same on its own */
static int repeated(long status, const char* method)
{
	return status == 303 ? strcmp(method, "HEAD") == 0 :
		(status != 301 && status != 302) || strcmp(method, "POST") != 0;
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <wchar.h>
#include <windows.h>
#include <winhttp.h>
#ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3
#define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3 0x00002000
#endif

/* method, sent (the caller's header lines), body (1 while one goes along), elsewhere (1 once a redirect left the server
   of the url), ending (the tick when the seconds are over, 0 without a limit) and expired follow the redirects */
typedef struct
{
	HINTERNET connection, request;
	wchar_t *address, *verb, *lines, *host, *path;
	const char *method, *sent;
	ULONGLONG ending;
	INTERNET_PORT port;
	DWORD secure;
	int body, elsewhere, expired;
} windows_request;

static wchar_t* wide(const char* text)
{
	int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, NULL, 0);
	wchar_t* result = count > 0 ? malloc((size_t)count * sizeof(wchar_t)) : NULL;
	if (result && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, result, count))
	{
		free(result);
		return NULL;
	}
	return result;
}

/* WinHTTP wants the request header lines separated by \r\n */
static wchar_t* header_lines(const char* lines)
{
	char* separated = malloc(strlen(lines) * 2 + 1);
	if (!separated)
		return NULL;
	size_t written = 0;
	for (const char* next = lines; *next; next++)
	{
		if (*next == '\n' && (next == lines || next[-1] != '\r'))
			separated[written++] = '\r';
		separated[written++] = *next;
	}
	separated[written] = 0;
	wchar_t* result = wide(separated);
	free(separated);
	return result;
}

/* Windows Server 2012 has no automatic proxy access type and its WinHTTP defaults to TLS 1.0, servers need 1.2 */
static HINTERNET created(void)
{
	HINTERNET session = WinHttpOpen(L"Strict", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, NULL, NULL, 0);
	if (!session)
		session = WinHttpOpen(L"Strict", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
			WINHTTP_NO_PROXY_BYPASS, 0);
	DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
	if (session && !WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)))
	{
		protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
		if (!WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)))
		{
			WinHttpCloseHandle(session);
			session = NULL;
		}
	}
	return session;
}

/* One session for the life of the program: about 2 KB stay behind for each one, also when it is closed. A session
   shares its cookies between requests, so windows_sent turns them off, as they are with curl */
static HINTERNET opened(void)
{
	static SRWLOCK guard = SRWLOCK_INIT;
	static HINTERNET kept = NULL;
	AcquireSRWLockExclusive(&guard);
	if (!kept)
		kept = created();
	HINTERNET session = kept;
	ReleaseSRWLockExclusive(&guard);
	return session;
}

static double windows_failure(const char* call)
{
	return failed("HttpFailed (Windows error %lu in %s)", (unsigned long)GetLastError(), call);
}

/* the header lines of the response, or with WINHTTP_QUERY_FLAG_REQUEST_HEADERS as kind of the request, without the
   first line (status or method), WinHTTP gives them with \r\n and an empty last line */
static int windows_headers(HINTERNET request, DWORD kind, collected* headers)
{
	DWORD size = 0;
	WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF | kind, WINHTTP_HEADER_NAME_BY_INDEX,
		WINHTTP_NO_OUTPUT_BUFFER, &size, WINHTTP_NO_HEADER_INDEX);
	wchar_t* raw = GetLastError() == ERROR_INSUFFICIENT_BUFFER ? malloc(size + sizeof(wchar_t)) : NULL;
	if (!raw || !WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF | kind, WINHTTP_HEADER_NAME_BY_INDEX, raw,
		&size, WINHTTP_NO_HEADER_INDEX))
	{
		free(raw);
		return 0;
	}
	raw[size / sizeof(wchar_t)] = 0;
	int bytes = WideCharToMultiByte(CP_UTF8, 0, raw, -1, NULL, 0, NULL, NULL);
	char* text = bytes > 0 ? malloc((size_t)bytes) : NULL;
	int converted = text && WideCharToMultiByte(CP_UTF8, 0, raw, -1, text, bytes, NULL, NULL);
	free(raw);
	char* line = converted ? strstr(text, "\r\n") : NULL;
	int kept = converted;
	while (kept && line && line[2])
	{
		char* start = line + 2;
		line = strstr(start, "\r\n");
		size_t length = line ? (size_t)(line - start) : strlen(start);
		kept = length == 0 || (appended(headers, start, length) && appended(headers, "\n", 1));
	}
	free(text);
	return kept;
}

/* Takes the caller's header lines that must stay behind off the request: an empty value with the replace flag removes
   one line and reports 12150 when none is left. 0 when a line could not be removed */
static int windows_left(HINTERNET handle, const char* lines, int withBody)
{
	for (const char* line = lines; *line; line += strcspn(line, "\r\n"), line += strspn(line, "\r\n"))
	{
		const char* name = line + strspn(line, " \t");
		size_t length = strcspn(name, ": \t\r\n");
		wchar_t header[128];
		if (length == 0 || carried(name, length, withBody))
			continue;
		int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, (int)length, header, 126);
		if (count <= 0)
			return 0;
		header[count] = L':';
		header[count + 1] = 0;
		while (WinHttpAddRequestHeaders(handle, header, (DWORD)-1L, WINHTTP_ADDREQ_FLAG_REPLACE))
			continue;
		if (GetLastError() != ERROR_WINHTTP_HEADER_NOT_FOUND)
			return 0;
	}
	return 1;
}

/* 1 when every header line the request still has is one of WinHTTP's own or may go along. They are read back as
   WinHTTP holds them, so nothing depends on reading the caller's lines the way WinHTTP does */
static int windows_checked(HINTERNET handle, int withBody)
{
	static const char* const own[] = { "host", "connection", "content-length" };
	collected lines = { 0 };
	lines.maximum = 1 << 20;
	int isSafe = windows_headers(handle, WINHTTP_QUERY_FLAG_REQUEST_HEADERS, &lines);
	for (const char* line = lines.data; isSafe && line && *line; line += strcspn(line, "\n"), line += *line == '\n')
	{
		size_t length = strcspn(line, ":\n");
		isSafe = carried(line, length, withBody) || named(line, length, own[0]) || named(line, length, own[1]) ||
			named(line, length, own[2]);
	}
	free(lines.data);
	return isSafe;
}

/* WinHTTP follows a redirect with the request as it is, so this runs before each one: a request that left the server
   of the url keeps only the lines that may go along, and the steps of the next request get the rest of the seconds.
   A request that could keep a line, or whose seconds are over, is closed instead, which ends it with an error */
static void CALLBACK windows_redirected(HINTERNET handle, DWORD_PTR context, DWORD status, void* address, DWORD length)
{
	windows_request* request = (windows_request*)context;
	URL_COMPONENTS parts = { 0 };
	DWORD answered = 0, size = sizeof(answered);
	parts.dwStructSize = sizeof(parts);
	parts.dwHostNameLength = (DWORD)-1;
	if (status != WINHTTP_CALLBACK_STATUS_REDIRECT || !request->request)
		return;
	int isKept = WinHttpQueryHeaders(handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, NULL, &answered,
		&size, NULL);
	if (!repeated((long)answered, request->method))
	{
		request->method = "GET";
		request->body = 0;
	}
	if (!address || !WinHttpCrackUrl((const wchar_t*)address, 0, 0, &parts) || parts.nPort != request->port ||
		(parts.nScheme == INTERNET_SCHEME_HTTPS) != (request->secure != 0) ||
		parts.dwHostNameLength != wcslen(request->host) ||
		_wcsnicmp(parts.lpszHostName, request->host, parts.dwHostNameLength) != 0)
		request->elsewhere = 1;
	LONGLONG rest = (LONGLONG)(request->ending - GetTickCount64());
	int limit = rest > 0 ? (int)rest : 0;
	request->expired = request->ending && rest <= 0;
	isKept = isKept && !request->expired &&
		(!request->ending || WinHttpSetTimeouts(handle, limit, limit, limit, limit));
	isKept = isKept && (!request->elsewhere || (windows_left(handle, request->sent, request->body) &&
		windows_checked(handle, request->body)));
	if (!isKept)
	{
		WinHttpCloseHandle(handle);
		request->request = NULL;
	}
}

static double windows_sent(windows_request* request, const char* body, DWORD milliseconds, DWORD* status,
	collected* headers, collected* content)
{
	HINTERNET session = opened();
	if (!session)
		return windows_failure("WinHttpOpen");
	request->connection = WinHttpConnect(session, request->host, request->port, 0);
	if (!request->connection)
		return windows_failure("WinHttpConnect");
	request->request = WinHttpOpenRequest(request->connection, request->verb, request->path, NULL, WINHTTP_NO_REFERER,
		WINHTTP_DEFAULT_ACCEPT_TYPES, request->secure);
	if (!request->request)
		return windows_failure("WinHttpOpenRequest");
	DWORD cookies = WINHTTP_DISABLE_COOKIES;
	if (!WinHttpSetTimeouts(request->request, milliseconds, milliseconds, milliseconds, milliseconds) ||
		!WinHttpSetOption(request->request, WINHTTP_OPTION_DISABLE_FEATURE, &cookies, sizeof(cookies)))
		return windows_failure("WinHttpSetOption");
	DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
	if (WinHttpSetStatusCallback(request->request, windows_redirected, WINHTTP_CALLBACK_FLAG_REDIRECT, 0) ==
		WINHTTP_INVALID_STATUS_CALLBACK)
		return windows_failure("WinHttpSetStatusCallback");
	if (!WinHttpSetOption(request->request, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy)))
		return windows_failure("WinHttpSetOption");
	DWORD size = (DWORD)strlen(body);
	if (!WinHttpSendRequest(request->request, request->lines[0] ? request->lines : WINHTTP_NO_ADDITIONAL_HEADERS,
		(DWORD)-1L, size ? (void*)body : WINHTTP_NO_REQUEST_DATA, size, size, (DWORD_PTR)request))
		return windows_failure("WinHttpSendRequest");
	DWORD statusSize = sizeof(*status);
	if (!WinHttpReceiveResponse(request->request, NULL) || !WinHttpQueryHeaders(request->request,
		WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, NULL, status, &statusSize, NULL))
	{
		if (request->expired)
			SetLastError(ERROR_WINHTTP_TIMEOUT);
		return windows_failure("WinHttpReceiveResponse");
	}
	if (!windows_headers(request->request, 0, headers))
		return headers->exceeded ? strict_fail("HttpResponseTooLarge") : windows_failure("WinHttpQueryHeaders");
	char chunk[65536];
	for (;;)
	{
		DWORD received = 0;
		if (!WinHttpReadData(request->request, chunk, sizeof(chunk), &received))
			return windows_failure("WinHttpReadData");
		if (received == 0)
			return 0;
		if (!appended(content, chunk, received))
			return content->exceeded ? strict_fail("HttpResponseTooLarge") : strict_fail("NotEnoughMemory");
	}
}

/* splits the url into host and path with query, only http and https with a host are accepted */
static int windows_parsed(windows_request* request, const char* url)
{
	URL_COMPONENTS parts = { 0 };
	parts.dwStructSize = sizeof(parts);
	parts.dwHostNameLength = parts.dwUrlPathLength = parts.dwExtraInfoLength = (DWORD)-1;
	request->address = wide(url);
	if (!request->address || !WinHttpCrackUrl(request->address, 0, 0, &parts) || parts.dwHostNameLength == 0 ||
		(parts.nScheme != INTERNET_SCHEME_HTTP && parts.nScheme != INTERNET_SCHEME_HTTPS))
		return 0;
	request->host = calloc((size_t)parts.dwHostNameLength + 1, sizeof(wchar_t));
	request->path = calloc((size_t)parts.dwUrlPathLength + parts.dwExtraInfoLength + 2, sizeof(wchar_t));
	if (!request->host || !request->path)
		return 0;
	wmemcpy(request->host, parts.lpszHostName, parts.dwHostNameLength);
	wmemcpy(request->path, parts.lpszUrlPath, parts.dwUrlPathLength);
	wmemcpy(request->path + parts.dwUrlPathLength, parts.lpszExtraInfo, parts.dwExtraInfoLength);
	request->port = parts.nPort;
	request->secure = parts.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0;
	return 1;
}

static double requested(const char* method, const char* url, const char* body, const char* lines, double seconds,
	double maximum)
{
	windows_request request = { 0 };
	collected headers = { 0 }, content = { 0 };
	headers.maximum = content.maximum = (size_t)maximum;
	DWORD status = 0;
	double result = windows_parsed(&request, url) ? 0 : strict_fail("InvalidHttpUrl");
	request.verb = wide(method);
	request.lines = header_lines(lines);
	request.method = method;
	request.sent = lines;
	request.body = body[0] != 0;
	request.ending = seconds > 0 ? GetTickCount64() + (ULONGLONG)(seconds * 1000) : 0;
	if (strict_bits(result) == 0 && (!request.verb || !request.lines))
		result = strict_fail("InvalidHttpText");
	if (strict_bits(result) == 0)
		result = windows_sent(&request, body, (DWORD)(seconds * 1000), &status, &headers, &content);
	if (strict_bits(result) == 0)
		result = responded((long)status, &headers, &content);
	if (request.request)
		WinHttpCloseHandle(request.request);
	if (request.connection)
		WinHttpCloseHandle(request.connection);
	free(request.address);
	free(request.verb);
	free(request.lines);
	free(request.host);
	free(request.path);
	free(headers.data);
	free(content.data);
	return result;
}

#else
#include <dlfcn.h>
#include <pthread.h>
#include <strings.h>
#include <time.h>

/* the few libcurl functions and numbers used, stable in its ABI for many years: loading it when first used builds a
   program without curl headers, macOS ships libcurl and Linux nearly always has libcurl.so.4 */
#define CURLOPT_WRITEDATA 10001
#define CURLOPT_URL 10002
#define CURLOPT_POSTFIELDS 10015
#define CURLOPT_HTTPHEADER 10023
#define CURLOPT_HEADERDATA 10029
#define CURLOPT_CUSTOMREQUEST 10036
#define CURLOPT_NOBODY 44
#define CURLOPT_POSTFIELDSIZE 60
#define CURLOPT_HTTPGET 80
#define CURLOPT_NOSIGNAL 99
#define CURLOPT_TIMEOUT_MS 155
#define CURLOPT_CONNECTTIMEOUT_MS 156
#define CURLOPT_WRITEFUNCTION 20011
#define CURLOPT_HEADERFUNCTION 20079
#define CURLINFO_RESPONSE_CODE 0x200002
#define CURLINFO_REDIRECT_URL 0x10001f
#define CURL_GLOBAL_DEFAULT 3

typedef struct curl_slist curl_slist;
typedef size_t (*curl_received)(char*, size_t, size_t, void*);
static struct
{
	void* (*easy_init)(void);
	int (*easy_setopt)(void*, int, ...);
	int (*easy_perform)(void*);
	int (*easy_getinfo)(void*, int, ...);
	void (*easy_cleanup)(void*);
	curl_slist* (*slist_append)(curl_slist*, const char*);
	void (*slist_free_all)(curl_slist*);
	const char* (*easy_strerror)(int);
	int ready;
} curl;
static pthread_once_t curl_once = PTHREAD_ONCE_INIT;

static void curl_loaded(void)
{
	const char* names[] = { "libcurl.so.4", "libcurl.so", "/usr/lib/libcurl.4.dylib", "libcurl.4.dylib" };
	void* library = NULL;
	for (size_t index = 0; !library && index < sizeof(names) / sizeof(names[0]); index++)
		library = dlopen(names[index], RTLD_NOW);
	if (!library)
		return;
	int (*global_init)(long) = (int (*)(long))dlsym(library, "curl_global_init");
	curl.easy_init = (void* (*)(void))dlsym(library, "curl_easy_init");
	curl.easy_setopt = (int (*)(void*, int, ...))dlsym(library, "curl_easy_setopt");
	curl.easy_perform = (int (*)(void*))dlsym(library, "curl_easy_perform");
	curl.easy_getinfo = (int (*)(void*, int, ...))dlsym(library, "curl_easy_getinfo");
	curl.easy_cleanup = (void (*)(void*))dlsym(library, "curl_easy_cleanup");
	curl.slist_append = (curl_slist* (*)(curl_slist*, const char*))dlsym(library, "curl_slist_append");
	curl.slist_free_all = (void (*)(curl_slist*))dlsym(library, "curl_slist_free_all");
	curl.easy_strerror = (const char* (*)(int))dlsym(library, "curl_easy_strerror");
	curl.ready = global_init && curl.easy_init && curl.easy_setopt && curl.easy_perform && curl.easy_getinfo &&
		curl.easy_cleanup && curl.slist_append && curl.slist_free_all && curl.easy_strerror &&
		global_init(CURL_GLOBAL_DEFAULT) == 0;
}

static size_t body_received(char* data, size_t size, size_t count, void* target)
{
	return appended(target, data, size * count) ? size * count : 0;
}

/* a status line starts the headers of another response (a redirect, 100 Continue): only the last ones are kept */
static size_t header_received(char* data, size_t size, size_t count, void* target)
{
	collected* headers = target;
	size_t length = size * count, line = length;
	if (length >= 5 && memcmp(data, "HTTP/", 5) == 0)
	{
		headers->used = 0;
		return length;
	}
	while (line > 0 && (data[line - 1] == '\n' || data[line - 1] == '\r'))
		line--;
	if (line == 0)
		return length;
	return appended(headers, data, line) && appended(headers, "\n", 1) ? length : 0;
}

/* the caller's header lines, once the request left the server of the url only the ones that may go along */
static curl_slist* curl_lines(const char* lines, int elsewhere, int withBody)
{
	curl_slist* list = NULL;
	char *copy = strdup(lines), *rest = NULL;
	for (char* line = copy ? strtok_r(copy, "\r\n", &rest) : NULL; line; line = strtok_r(NULL, "\r\n", &rest))
	{
		const char* name = line + strspn(line, " \t");
		if (!elsewhere || carried(name, strcspn(name, ":; \t"), withBody))
			list = curl.slist_append(list, line);
	}
	free(copy);
	return list;
}

/* 1 when both http or https urls have the same scheme, host and port (80 and 443 when none is written). A host with
   a user, an escape or other signs is never the same, so nothing depends on reading it the way curl does */
static int same_server(const char* first, const char* second)
{
	static const char plain[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_:[]";
	const char* hosts[2];
	size_t lengths[2];
	long ports[2];
	int secure[2];
	for (int index = 0; index < 2; index++)
	{
		const char* url = index ? second : first;
		secure[index] = strncmp(url, "https://", 8) == 0;
		hosts[index] = url + (secure[index] ? 8 : 7);
		size_t length = strcspn(hosts[index], "/?#");
		if (strspn(hosts[index], plain) < length)
			return 0;
		const char* port = NULL;
		for (size_t at = length; at > 0 && hosts[index][at - 1] != ']' && !port; at--)
			if (hosts[index][at - 1] == ':')
				port = hosts[index] + at;
		lengths[index] = port ? (size_t)(port - 1 - hosts[index]) : length;
		ports[index] = port && port < hosts[index] + length ? strtol(port, NULL, 10) : secure[index] ? 443 : 80;
	}
	return secure[0] == secure[1] && ports[0] == ports[1] && lengths[0] == lengths[1] &&
		strncasecmp(hosts[0], hosts[1], lengths[0]) == 0;
}

static double curl_sent(void* handle, const char* method, const char* body, long milliseconds, collected* headers,
	collected* content)
{
	if (strcmp(method, "HEAD") == 0)
		curl.easy_setopt(handle, CURLOPT_NOBODY, 1L);
	else if (strcmp(method, "GET") != 0 || body[0])
	{
		curl.easy_setopt(handle, CURLOPT_POSTFIELDSIZE, (long)strlen(body));
		curl.easy_setopt(handle, CURLOPT_POSTFIELDS, body);
	}
	else
		curl.easy_setopt(handle, CURLOPT_HTTPGET, 1L);
	curl.easy_setopt(handle, CURLOPT_CUSTOMREQUEST, method);
	curl.easy_setopt(handle, CURLOPT_TIMEOUT_MS, milliseconds);
	curl.easy_setopt(handle, CURLOPT_CONNECTTIMEOUT_MS, milliseconds);
	curl.easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
	curl.easy_setopt(handle, CURLOPT_WRITEFUNCTION, (curl_received)body_received);
	curl.easy_setopt(handle, CURLOPT_WRITEDATA, content);
	curl.easy_setopt(handle, CURLOPT_HEADERFUNCTION, (curl_received)header_received);
	curl.easy_setopt(handle, CURLOPT_HEADERDATA, headers);
	int code = curl.easy_perform(handle);
	if (code == 0)
		return 0;
	return content->exceeded || headers->exceeded ? strict_fail("HttpResponseTooLarge") :
		failed("HttpFailed (curl error %d: %s)", code, curl.easy_strerror(code));
}

/* the next request of a redirect: its address, and GET without a body unless the request is repeated */
static double curl_redirected(char** address, const char* next, const char** method, const char** body, long status)
{
	char* copied = strdup(next);
	if (!copied)
		return strict_fail("NotEnoughMemory");
	free(*address);
	*address = copied;
	if (!repeated(status, *method))
	{
		*method = "GET";
		*body = "";
	}
	return 0;
}

static double curl_now(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

/* Follows redirects itself instead of letting curl do it: the header lines, the method and the rest of the seconds
   are set for each request, the same way with every version of libcurl. 28 is curl's own error for a timeout */
static double requested(const char* method, const char* url, const char* body, const char* lines, double seconds,
	double maximum)
{
	pthread_once(&curl_once, curl_loaded);
	void* handle = curl.ready ? curl.easy_init() : NULL;
	if (!handle)
		return strict_fail("HttpFailed (libcurl.so.4 or libcurl.4.dylib not found)");
	collected headers = { 0 }, content = { 0 };
	headers.maximum = content.maximum = (size_t)maximum;
	curl_slist* list = NULL;
	char* address = strdup(url);
	double result = address ? 0 : strict_fail("NotEnoughMemory"), ending = curl_now() + seconds;
	long status = 0;
	int elsewhere = 0;
	for (int followed = 0; strict_bits(result) == 0; followed++)
	{
		char* next = NULL;
		double rest = seconds > 0 ? ending - curl_now() : 1;
		curl.slist_free_all(list);
		list = curl_lines(lines, elsewhere, body[0] != 0);
		headers.used = content.used = 0;
		curl.easy_setopt(handle, CURLOPT_URL, address);
		curl.easy_setopt(handle, CURLOPT_HTTPHEADER, list);
		result = rest <= 0 ? failed("HttpFailed (curl error %d: %s)", 28, curl.easy_strerror(28)) :
			curl_sent(handle, method, body, seconds > 0 ? (long)(rest * 1000) + 1 : 0, &headers, &content);
		if (strict_bits(result) == 0 && curl.easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status) != 0)
			result = strict_fail("HttpFailed (curl_easy_getinfo)");
		if (strict_bits(result) != 0 || curl.easy_getinfo(handle, CURLINFO_REDIRECT_URL, &next) != 0 || !next ||
			(strncmp(address, "https://", 8) == 0 && strncmp(next, "http://", 7) == 0))
			break;
		result = followed == 10 ? strict_fail("HttpFailed (more than 10 redirects)") :
			!valid_url(next) ? strict_fail("HttpFailed (redirect to another protocol)") :
			curl_redirected(&address, next, &method, &body, status);
		elsewhere = elsewhere || (strict_bits(result) == 0 && !same_server(url, address));
	}
	if (strict_bits(result) == 0)
		result = responded(status, &headers, &content);
	curl.easy_cleanup(handle);
	curl.slist_free_all(list);
	free(address);
	free(headers.data);
	free(content.data);
	return result;
}
#endif
#endif

STRICT_EXPORT double Http_Request(double self, double method, double url, double body, double headerLines,
	double seconds, double maximum)
{
	return valid_url(text_of(url)) ? requested(text_of(method), text_of(url), text_of(body), text_of(headerLines),
		seconds, maximum) : strict_fail("InvalidHttpUrl");
}

/* Started requests run on threads of their own (on the web right away, it has no threads), Polled gives "0\n\n" while
   one runs and its result once. A request number is its slot plus 64 times the slot's earlier uses, an old number never
   gets the response of a newer request. */
#define REQUESTS 64
static struct
{
	char *method, *url, *body, *lines, *text;
	double seconds, maximum, result;
	uint64_t uses;
	int state;
} requests[REQUESTS];

#ifdef _WIN32
static SRWLOCK guard = SRWLOCK_INIT;
static void locked(void) { AcquireSRWLockExclusive(&guard); }
static void unlocked(void) { ReleaseSRWLockExclusive(&guard); }
#elif !defined(__EMSCRIPTEN__)
static pthread_mutex_t guard = PTHREAD_MUTEX_INITIALIZER;
static void locked(void) { pthread_mutex_lock(&guard); }
static void unlocked(void) { pthread_mutex_unlock(&guard); }
#else
static void locked(void) {}
static void unlocked(void) {}
#endif

static void released(size_t slot)
{
	free(requests[slot].method);
	free(requests[slot].url);
	free(requests[slot].body);
	free(requests[slot].lines);
}

static void worked(size_t slot)
{
	free(returned);
	returned = NULL;
	double result = requested(requests[slot].method, requests[slot].url, requests[slot].body, requests[slot].lines,
		requests[slot].seconds, requests[slot].maximum);
	released(slot);
	locked();
	requests[slot].result = result;
	requests[slot].text = returned;
	requests[slot].state = 2;
	unlocked();
	returned = NULL;
}

#ifdef _WIN32
static DWORD WINAPI working(void* slot) { worked((size_t)slot); return 0; }
static int thread_started(size_t slot)
{
	HANDLE thread = CreateThread(0, 0, working, (void*)slot, 0, 0);
	if (!thread)
		return 0;
	CloseHandle(thread);
	return 1;
}
#elif !defined(__EMSCRIPTEN__)
static void* working(void* slot) { worked((size_t)slot); return 0; }
static int thread_started(size_t slot)
{
	pthread_t thread;
	if (pthread_create(&thread, 0, working, (void*)slot) != 0)
		return 0;
	pthread_detach(thread);
	return 1;
}
#else
static int thread_started(size_t slot) { worked(slot); return 1; }
#endif

STRICT_EXPORT double Http_Start(double self, double method, double url, double body, double headerLines,
	double seconds, double maximum)
{
	if (!valid_url(text_of(url)))
		return strict_fail("InvalidHttpUrl");
	locked();
	size_t slot = 0;
	while (slot < REQUESTS && requests[slot].state)
		slot++;
	if (slot < REQUESTS)
		requests[slot].state = 1;
	unlocked();
	if (slot == REQUESTS)
		return strict_fail("TooManyHttpRequests");
	requests[slot].method = strdup(text_of(method));
	requests[slot].url = strdup(text_of(url));
	requests[slot].body = strdup(text_of(body));
	requests[slot].lines = strdup(text_of(headerLines));
	requests[slot].seconds = seconds;
	requests[slot].maximum = maximum;
	double number = (double)(requests[slot].uses * REQUESTS + slot + 1);
	int copied = requests[slot].method && requests[slot].url && requests[slot].body && requests[slot].lines;
	if (copied && thread_started(slot))
		return number;
	released(slot);
	locked();
	requests[slot].state = 0;
	unlocked();
	return strict_fail(copied ? "HttpFailed (no thread for the request)" : "NotEnoughMemory");
}

STRICT_EXPORT double Http_Poll(double self, double request)
{
	uint64_t number = request >= 1 && request < 1e15 ? (uint64_t)request : 0;
	size_t slot = number ? (size_t)((number - 1) % REQUESTS) : 0;
	locked();
	int state = number && (double)number == request && requests[slot].uses == (number - 1) / REQUESTS ?
		requests[slot].state : 0;
	double result = state == 0 ? strict_fail("InvalidHttpRequest") : state == 1 ? strict_text_result("0\n\n") :
		requests[slot].result;
	if (state == 2)
	{
		free(returned);
		returned = requests[slot].text;
		requests[slot].state = 0;
		requests[slot].uses++;
	}
	unlocked();
	return result;
}
