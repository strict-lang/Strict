/* HTTP and HTTPS requests: method, url, body and request header lines ("Name: value", one per line) give one text,
   "<status>\n<header lines, each ending in \n>\n<body>" (Http.Response reads it). Windows uses WinHTTP, Linux and
   macOS libcurl (loaded when first used), the web a synchronous XMLHttpRequest; the OS or curl checks certificates.
   Bodies are texts: their bytes (UTF-8, also a zero byte) pass through unchanged. Failures: InvalidHttpUrl,
   InvalidHttpText (a zero byte in the method, url or header lines), HttpResponseTooLarge (more than maximum bytes) and
   HttpFailed with what the platform reported.
   A redirect is followed (10 at most) while it stays at the same scheme, host and port. Every other redirect is not
   followed, its response (301, 302, 303, 307 or 308 with the Location line) is the result. A caller that needs another
   host asks for it with elsewhere: then only harmless header lines go along (carried below), so a key is safe under any
   name, also when a later redirect leads back. Never followed are a redirect from https to http and one from another
   computer to this one (is_own), which would reach services that trust their own computer. The seconds count for the
   whole chain. The browser follows redirects itself and does not show them: when the answer came from another origin
   nobody asked for, the request fails; current ones drop Authorization on the way and take no Cookie line from a
   script. */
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

/* the method, the url and the header lines are read up to a zero byte by every platform, so one with a zero byte inside
   would ask for something else than its text says */
static int whole(double value)
{
	return strlen(text_of(value)) == strict_text_size(value);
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
EM_JS_DEPS(http, "malloc,$UTF8ToString");
EM_JS(strict_sized_text*, http_requested, (const char* method, const char* url, const char* body, size_t size,
	const char* lines, int elsewhere), {
	function sized(text)
	{
		var bytes = new TextEncoder().encode(text);
		var result = _malloc(bytes.length + 9);
		if (result)
		{
			HEAPU8.fill(0, result, result + 8);
			for (var index = 0, left = bytes.length; index < 6; index++, left = Math.floor(left / 256))
				HEAPU8[result + index] = left % 256;
			HEAPU8.set(bytes, result + 8);
			HEAPU8[result + 8 + bytes.length] = 0;
		}
		return result;
	}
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
		var content = new TextDecoder().decode(HEAPU8.slice(body, body + size));
		request.send(content.length ? content : null);
		if (!elsewhere && new URL(request.responseURL).origin != new URL(UTF8ToString(url)).origin)
			return sized("!redirect to another host");
		var received = request.getAllResponseHeaders().split(String.fromCharCode(13)).join("");
		return sized(request.status + newline + received + newline + request.responseText);
	}
	catch (error)
	{
		return sized("!" + error);
	}
});

static double requested(const char* method, const char* url, const char* body, size_t size, const char* lines,
	double seconds, double maximum, int elsewhere)
{
	strict_sized_text* text = http_requested(method, url, body, size, lines, elsewhere);
	if (!text)
		return strict_fail("NotEnoughMemory");
	if (text->data[0] == '!')
	{
		double result = failed("HttpFailed (%s)", text->data + 1);
		free(text);
		return result;
	}
	char* separator = strstr(text->data, "\n\n");
	if (separator && text->size - (size_t)(separator + 2 - text->data) > (size_t)maximum)
	{
		free(text);
		return strict_fail("HttpResponseTooLarge");
	}
	free(returned);
	returned = (char*)text;
	return strict_sized_result(text);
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
	strict_sized_text* sized = malloc(sizeof(strict_sized_text) + size);
	if (!sized)
		return strict_fail("NotEnoughMemory");
	char* text = sized->data;
	size_t written = (size_t)snprintf(text, size, "%ld\n", status);
	if (headers->used)
		memcpy(text + written, headers->data, headers->used);
	written += headers->used;
	text[written++] = '\n';
	if (content->used)
		memcpy(text + written, content->data, content->used);
	text[written + content->used] = 0;
	sized->size = written + content->used;
	free(returned);
	returned = (char*)sized;
	return strict_sized_result(sized);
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
   GET (a HEAD stays one) and after 301 and 302 a POST becomes a GET */
static int repeated(long status, const char* method)
{
	return status == 303 ? strcmp(method, "HEAD") == 0 :
		(status != 301 && status != 302) || strcmp(method, "POST") != 0;
}

/* the caller's header lines that may go along to another server, each ending in \n. The text is made of the names and
   values found here, so nothing depends on reading the lines the way WinHTTP or curl does */
static char* carried_lines(const char* lines, int withBody)
{
	char* kept = malloc(strlen(lines) + 2);
	size_t used = 0;
	for (const char* line = lines; kept && *line; line += strcspn(line, "\r\n"), line += strspn(line, "\r\n"))
	{
		const char* name = line + strspn(line, " \t");
		size_t length = strcspn(name, "\r\n");
		if (!carried(name, strcspn(name, ":; \t\r\n"), withBody))
			continue;
		memcpy(kept + used, name, length);
		used += length;
		kept[used++] = '\n';
	}
	if (kept)
		kept[used] = 0;
	return kept;
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <wchar.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>
#include <shlwapi.h>
#define strncasecmp _strnicmp
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <netinet/in.h>
#include <pthread.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#endif

/* the host and the port of a http or https url (80 and 443 when none is written). 0 for a host with a user, an escape
   or other signs, such a host is never the same and never followed, so nothing depends on reading it the way others
   do */
static int host_of(const char* url, const char** host, size_t* length, long* port)
{
	static const char plain[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_:[]";
	int secure = strncmp(url, "https://", 8) == 0;
	*host = url + (secure ? 8 : 7);
	*length = strcspn(*host, "/?#");
	if (*length == 0 || strspn(*host, plain) < *length)
		return 0;
	const char* found = NULL;
	for (size_t at = *length; at > 0 && (*host)[at - 1] != ']' && !found; at--)
		if ((*host)[at - 1] == ':')
			found = *host + at;
	*port = found && found < *host + *length ? strtol(found, NULL, 10) : secure ? 443 : 80;
	if (found)
		*length = (size_t)(found - 1 - *host);
	return *length > 0;
}

/* 1 when both http or https urls have the same scheme, host and port */
static int same_server(const char* first, const char* second)
{
	const char *host, *other;
	size_t length, otherLength;
	long port, otherPort;
	return host_of(first, &host, &length, &port) && host_of(second, &other, &otherLength, &otherPort) &&
		(strncmp(first, "https://", 8) == 0) == (strncmp(second, "https://", 8) == 0) && port == otherPort &&
		length == otherLength && strncasecmp(host, other, length) == 0;
}

/* 1 when a socket can be bound to the address, which only works with an address of this computer (127.0.0.1 and ::1,
   0.0.0.0 and the ones of its network cards), and for the link local ones (169.254.x.x and fe80::), where services
   for this computer alone answer */
static int is_own_address(const struct addrinfo* found)
{
	struct sockaddr_in plain = { 0 };
	const struct sockaddr* address = found->ai_addr;
	size_t size = found->ai_addrlen;
	int family = found->ai_family;
	if (family == AF_INET6)
	{
		const struct in6_addr* long_address = &((const struct sockaddr_in6*)address)->sin6_addr;
		if (IN6_IS_ADDR_LINKLOCAL(long_address))
			return 1;
		if (IN6_IS_ADDR_V4MAPPED(long_address) || IN6_IS_ADDR_V4COMPAT(long_address))
		{
			plain.sin_family = AF_INET;
			memcpy(&plain.sin_addr, (const unsigned char*)long_address + 12, 4);
			if (IN6_IS_ADDR_LOOPBACK(long_address))
				return 1;
			address = (const struct sockaddr*)&plain;
			size = sizeof(plain);
			family = AF_INET;
		}
	}
	if (family == AF_INET)
	{
		uint32_t bits = ntohl(((const struct sockaddr_in*)address)->sin_addr.s_addr);
		if (bits >> 24 == 127 || bits >> 24 == 0 || bits >> 16 == 0xA9FE)
			return 1;
	}
#ifdef _WIN32
	SOCKET probe = socket(family, SOCK_DGRAM, 0);
	int isOwn = probe != INVALID_SOCKET && bind(probe, address, (int)size) == 0;
	if (probe != INVALID_SOCKET)
		closesocket(probe);
#else
	int probe = socket(family, SOCK_DGRAM, 0);
	int isOwn = probe >= 0 && bind(probe, address, (socklen_t)size) == 0;
	if (probe >= 0)
		close(probe);
#endif
	return isOwn;
}

/* 1 when one of the addresses the host of the url has now belongs to this computer, or when its host has none */
static int is_own(const char* url)
{
	const char* host;
	size_t length;
	long port;
	char name[256];
	if (!host_of(url, &host, &length, &port) || length >= sizeof(name))
		return 1;
	if (host[0] == '[' && length > 2)
	{
		host++;
		length -= 2;
	}
	memcpy(name, host, length);
	name[length] = 0;
#ifdef _WIN32
	WSADATA started;
	if (WSAStartup(MAKEWORD(2, 2), &started) != 0)
		return 1;
#endif
	struct addrinfo hints = { 0 }, *found = NULL;
	hints.ai_socktype = SOCK_DGRAM;
	int isOwn = getaddrinfo(name, NULL, &hints, &found) != 0;
	if (!isOwn)
	{
		for (const struct addrinfo* next = found; next && !isOwn; next = next->ai_next)
			isOwn = is_own_address(next);
		freeaddrinfo(found);
	}
#ifdef _WIN32
	WSACleanup();
#endif
	return isOwn;
}

/* 1 when the redirect from one address to the next one is followed */
static int followed(const char* address, const char* next, int elsewhere)
{
	const char* host;
	size_t length;
	long port;
	if (!valid_url(next) || !host_of(next, &host, &length, &port) ||
		(strncmp(address, "https://", 8) == 0 && strncmp(next, "http://", 7) == 0))
		return 0;
	return same_server(address, next) || (elsewhere && (!is_own(next) || is_own(address)));
}

#ifdef _WIN32
#ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3
#define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3 0x00002000
#endif

typedef struct
{
	HINTERNET connection, request;
	wchar_t *address, *verb, *lines, *host, *path;
	INTERNET_PORT port;
	DWORD secure, failure, count;
	HANDLE done, closed;
	double ending;
	char chunk[65536];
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
	HINTERNET session = WinHttpOpen(L"Strict", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, NULL, NULL,
		WINHTTP_FLAG_ASYNC);
	if (!session)
		session = WinHttpOpen(L"Strict", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
			WINHTTP_NO_PROXY_BYPASS, WINHTTP_FLAG_ASYNC);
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

/* the header lines of the response without its status line, WinHTTP gives them with \r\n and an empty last line */
static int windows_headers(HINTERNET request, collected* headers)
{
	DWORD size = 0;
	WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX,
		WINHTTP_NO_OUTPUT_BUFFER, &size, WINHTTP_NO_HEADER_INDEX);
	wchar_t* raw = GetLastError() == ERROR_INSUFFICIENT_BUFFER ? malloc(size + sizeof(wchar_t)) : NULL;
	if (!raw || !WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw,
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

/* the address the Location line of a redirect names, seen from the one that was asked, NULL without one */
static char* windows_next(const windows_request* request)
{
	wchar_t location[8192], combined[8192];
	DWORD size = sizeof(location), length = 8192;
	if (!WinHttpQueryHeaders(request->request, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, location, &size,
		WINHTTP_NO_HEADER_INDEX) || FAILED(UrlCombineW(request->address, location, combined, &length, 0)))
		return NULL;
	int bytes = WideCharToMultiByte(CP_UTF8, 0, combined, -1, NULL, 0, NULL, NULL);
	char* next = bytes > 0 ? malloc((size_t)bytes) : NULL;
	if (next)
		WideCharToMultiByte(CP_UTF8, 0, combined, -1, next, bytes, NULL, NULL);
	return next;
}

static double now(void)
{
	return (double)GetTickCount64() / 1000;
}

static void CALLBACK windows_told(HINTERNET handle, DWORD_PTR context, DWORD status, LPVOID info, DWORD length)
{
	windows_request* request = (windows_request*)context;
	(void)handle;
	if (!request)
		return;
	if (status == WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING)
	{
		SetEvent(request->closed);
		return;
	}
	request->failure = status == WINHTTP_CALLBACK_STATUS_REQUEST_ERROR ? ((WINHTTP_ASYNC_RESULT*)info)->dwError : 0;
	request->count = length;
	SetEvent(request->done);
}

/* waits for the end of a step that was started. WinHTTP counts its own limits anew for each step and each byte that
   arrives, so a slow server would never be late: here one end counts for all steps, 0 is without a limit */
static int windows_waited(windows_request* request, BOOL isStarted)
{
	if (!isStarted)
		return 0;
	double rest = request->ending - now();
	DWORD milliseconds = request->ending == 0 ? INFINITE : rest <= 0 ? 0 : (DWORD)(rest * 1000) + 1;
	DWORD error = WaitForSingleObject(request->done, milliseconds) == WAIT_OBJECT_0 ? request->failure
		: ERROR_WINHTTP_TIMEOUT;
	SetLastError(error);
	return error == 0;
}

/* calls windows_told at the end of each step, a request without closed never told anything */
static int windows_listening(windows_request* request)
{
	DWORD_PTR context = (DWORD_PTR)request;
	DWORD steps = WINHTTP_CALLBACK_FLAG_ALL_COMPLETIONS | WINHTTP_CALLBACK_FLAG_HANDLES;
	HANDLE closed = CreateEventW(NULL, TRUE, FALSE, NULL);
	request->done = CreateEventW(NULL, FALSE, FALSE, NULL);
	request->closed = closed;
	if (request->done && closed && WinHttpSetOption(request->request, WINHTTP_OPTION_CONTEXT_VALUE, &context,
		sizeof(context)) && WinHttpSetStatusCallback(request->request, windows_told, steps, 0) !=
		WINHTTP_INVALID_STATUS_CALLBACK)
		return 1;
	request->closed = NULL;
	if (closed)
		CloseHandle(closed);
	return 0;
}

/* a step that still runs uses the texts and the chunk of the request, they stay until WinHTTP tells its end */
static void windows_closed(windows_request* request)
{
	if (request->request && WinHttpCloseHandle(request->request) && request->closed)
		WaitForSingleObject(request->closed, INFINITE);
	if (request->connection)
		WinHttpCloseHandle(request->connection);
	if (request->done)
		CloseHandle(request->done);
	if (request->closed)
		CloseHandle(request->closed);
}

static double windows_sent(windows_request* request, const char* body, size_t bodySize, DWORD milliseconds,
	DWORD* status, collected* headers, collected* content)
{
	request->ending = milliseconds ? now() + milliseconds / 1000.0 : 0;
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
	if (!windows_listening(request))
		return windows_failure("WinHttpSetStatusCallback");
	DWORD cookies = WINHTTP_DISABLE_COOKIES;
	if (!WinHttpSetTimeouts(request->request, milliseconds, milliseconds, milliseconds, milliseconds) ||
		!WinHttpSetOption(request->request, WINHTTP_OPTION_DISABLE_FEATURE, &cookies, sizeof(cookies)))
		return windows_failure("WinHttpSetOption");
	DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
	if (!WinHttpSetOption(request->request, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy)))
		return windows_failure("WinHttpSetOption");
	DWORD size = (DWORD)bodySize;
	if (!windows_waited(request, WinHttpSendRequest(request->request, request->lines[0] ? request->lines
		: WINHTTP_NO_ADDITIONAL_HEADERS, (DWORD)-1L, size ? (void*)body : WINHTTP_NO_REQUEST_DATA, size, size,
		(DWORD_PTR)request)))
		return windows_failure("WinHttpSendRequest");
	DWORD statusSize = sizeof(*status);
	if (!windows_waited(request, WinHttpReceiveResponse(request->request, NULL)) ||
		!WinHttpQueryHeaders(request->request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, NULL, status,
		&statusSize, NULL))
		return windows_failure("WinHttpReceiveResponse");
	if (!windows_headers(request->request, headers))
		return headers->exceeded ? strict_fail("HttpResponseTooLarge") : windows_failure("WinHttpQueryHeaders");
	for (;;)
	{
		if (!windows_waited(request, WinHttpReadData(request->request, request->chunk, sizeof(request->chunk),
			NULL)))
			return windows_failure("WinHttpReadData");
		if (request->count == 0)
			return 0;
		if (!appended(content, request->chunk, request->count))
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

/* one request and its response, a redirect is not followed: next is the address it names */
static double exchanged(const char* method, const char* address, const char* body, size_t bodySize, const char* lines,
	long milliseconds, long* status, collected* headers, collected* content, char** next)
{
	windows_request request = { 0 };
	DWORD code = 0;
	double result = windows_parsed(&request, address) ? 0 : strict_fail("InvalidHttpUrl");
	request.verb = wide(method);
	request.lines = header_lines(lines);
	if (strict_bits(result) == 0 && (!request.verb || !request.lines))
		result = strict_fail("InvalidHttpText");
	if (strict_bits(result) == 0)
		result = windows_sent(&request, body, bodySize, (DWORD)milliseconds, &code, headers, content);
	*status = (long)code;
	if (strict_bits(result) == 0)
		*next = windows_next(&request);
	windows_closed(&request);
	free(request.address);
	free(request.verb);
	free(request.lines);
	free(request.host);
	free(request.path);
	return result;
}

static double late(void)
{
	SetLastError(ERROR_WINHTTP_TIMEOUT);
	return windows_failure("WinHttpReceiveResponse");
}

#else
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

static curl_slist* curl_lines(const char* lines)
{
	curl_slist* list = NULL;
	char *copy = strict_copied(lines), *rest = NULL;
	for (char* line = copy ? strtok_r(copy, "\r\n", &rest) : NULL; line; line = strtok_r(NULL, "\r\n", &rest))
		list = curl.slist_append(list, line);
	free(copy);
	return list;
}

static double curl_sent(void* handle, const char* method, const char* body, size_t bodySize, long milliseconds,
	collected* headers, collected* content)
{
	if (strcmp(method, "HEAD") == 0)
		curl.easy_setopt(handle, CURLOPT_NOBODY, 1L);
	else if (strcmp(method, "GET") != 0 || bodySize)
	{
		curl.easy_setopt(handle, CURLOPT_POSTFIELDSIZE, (long)bodySize);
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

/* one request and its response, a redirect is not followed: next is the address it names */
static double exchanged(const char* method, const char* address, const char* body, size_t bodySize, const char* lines,
	long milliseconds, long* status, collected* headers, collected* content, char** next)
{
	pthread_once(&curl_once, curl_loaded);
	void* handle = curl.ready ? curl.easy_init() : NULL;
	if (!handle)
		return strict_fail("HttpFailed (libcurl.so.4 or libcurl.4.dylib not found)");
	curl_slist* list = curl_lines(lines);
	char* named_next = NULL;
	curl.easy_setopt(handle, CURLOPT_URL, address);
	curl.easy_setopt(handle, CURLOPT_HTTPHEADER, list);
	double result = curl_sent(handle, method, body, bodySize, milliseconds, headers, content);
	if (strict_bits(result) == 0 && curl.easy_getinfo(handle, CURLINFO_RESPONSE_CODE, status) != 0)
		result = strict_fail("HttpFailed (curl_easy_getinfo)");
	if (strict_bits(result) == 0 && curl.easy_getinfo(handle, CURLINFO_REDIRECT_URL, &named_next) == 0 && named_next)
		*next = strict_copied(named_next);
	curl.easy_cleanup(handle);
	curl.slist_free_all(list);
	return result;
}

static double now(void)
{
	struct timespec time;
	clock_gettime(CLOCK_MONOTONIC, &time);
	return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

/* 28 is curl's own error for a timeout */
static double late(void)
{
	pthread_once(&curl_once, curl_loaded);
	return failed("HttpFailed (curl error 28: %s)", curl.ready ? curl.easy_strerror(28) : "timeout");
}
#endif

/* Follows redirects itself instead of letting WinHTTP or curl do it: whether one is followed, the header lines, the
   method and the rest of the seconds are decided for each request, the same way on every platform */
static double requested(const char* method, const char* url, const char* body, size_t size, const char* lines,
	double seconds, double maximum, int elsewhere)
{
	collected headers = { 0 }, content = { 0 };
	headers.maximum = content.maximum = (size_t)maximum;
	char *address = strict_copied(url), *fewer = NULL;
	double result = address ? 0 : strict_fail("NotEnoughMemory"), ending = now() + seconds;
	long status = 0;
	for (int count = 0; strict_bits(result) == 0; count++)
	{
		char* next = NULL;
		double rest = seconds > 0 ? ending - now() : 1;
		headers.used = content.used = 0;
		result = rest <= 0 ? late() : exchanged(method, address, body, size, fewer ? fewer : lines,
			seconds > 0 ? (long)(rest * 1000) + 1 : 0, &status, &headers, &content, &next);
		int isMoved = status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
		if (strict_bits(result) != 0 || !next || !isMoved || !followed(address, next, elsewhere))
		{
			free(next);
			break;
		}
		if (count == 10)
			result = strict_fail("HttpFailed (more than 10 redirects)");
		if (!repeated(status, method))
		{
			method = "GET";
			body = "";
			size = 0;
		}
		if (fewer || !same_server(url, next))
		{
			free(fewer);
			fewer = carried_lines(lines, size != 0);
			if (!fewer)
				result = strict_fail("NotEnoughMemory");
		}
		free(address);
		address = next;
	}
	if (strict_bits(result) == 0)
		result = responded(status, &headers, &content);
	free(address);
	free(fewer);
	free(headers.data);
	free(content.data);
	return result;
}
#endif

STRICT_EXPORT double Http_Request(double self, double method, double url, double body, double headerLines,
	double seconds, double maximum, double isElsewhere)
{
	if (!valid_url(text_of(url)))
		return strict_fail("InvalidHttpUrl");
	if (!whole(method) || !whole(url) || !whole(headerLines))
		return strict_fail("InvalidHttpText");
	return requested(text_of(method), text_of(url), text_of(body), (size_t)strict_text_size(body), text_of(headerLines),
		seconds, maximum, isElsewhere != 0);
}

/* Started requests run on threads of their own (on the web right away, it has no threads), Polled gives "0\n\n" while
   one runs and its result once. A request number is its slot plus 64 times the slot's earlier uses, an old number never
   gets the response of a newer request. */
#define REQUESTS 64
static struct
{
	char *method, *url, *body, *lines, *text;
	size_t size;
	double seconds, maximum, result;
	uint64_t uses;
	int state, elsewhere;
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
	double result = requested(requests[slot].method, requests[slot].url, requests[slot].body, requests[slot].size, requests[slot].lines,
		requests[slot].seconds, requests[slot].maximum, requests[slot].elsewhere);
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
	double seconds, double maximum, double isElsewhere)
{
	if (!valid_url(text_of(url)))
		return strict_fail("InvalidHttpUrl");
	if (!whole(method) || !whole(url) || !whole(headerLines))
		return strict_fail("InvalidHttpText");
	locked();
	size_t slot = 0;
	while (slot < REQUESTS && requests[slot].state)
		slot++;
	if (slot < REQUESTS)
		requests[slot].state = 1;
	unlocked();
	if (slot == REQUESTS)
		return strict_fail("TooManyHttpRequests");
	requests[slot].method = strict_copied(text_of(method));
	requests[slot].url = strict_copied(text_of(url));
	requests[slot].size = (size_t)strict_text_size(body);
	requests[slot].body = malloc(requests[slot].size + 1);
	if (requests[slot].body)
		memcpy(requests[slot].body, text_of(body), requests[slot].size + 1);
	requests[slot].lines = strict_copied(text_of(headerLines));
	requests[slot].seconds = seconds;
	requests[slot].maximum = maximum;
	requests[slot].elsewhere = isElsewhere != 0;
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
