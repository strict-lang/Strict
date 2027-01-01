/* TCP/IP sockets: a client connects to a host, a server listens and accepts, both send and receive bytes.
   The handle of a socket is its number, 0 is no socket. Windows uses winsock2, the other systems BSD sockets. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#endif
#include "strict.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#include <windows.h>
#define close_socket closesocket
typedef int socket_size;
typedef SOCKET socket_handle;
#define no_socket INVALID_SOCKET
#else
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <netdb.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#define close_socket close
typedef socklen_t socket_size;
typedef int socket_handle;
#define no_socket -1
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifdef _WIN32
static INIT_ONCE startup = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK started(PINIT_ONCE once, PVOID argument, PVOID* context)
{
	WSADATA data;
	return WSAStartup(MAKEWORD(2, 2), &data) == 0;
}
#endif

/* The number of a socket is its whole handle (Windows has 64 bits for it), every other number is no socket. */
static socket_handle handle_of(double number)
{
#ifdef _WIN32
	return number >= 1 && number <= 9007199254740991.0 ? (socket_handle)number : no_socket;
#else
	return number >= 1 && number <= 2147483647.0 ? (socket_handle)number : no_socket;
#endif
}

/* A send to a closed connection fails, it never ends the program with SIGPIPE (macOS has no flag for one send). */
static socket_handle without_signal(socket_handle handle)
{
#ifdef SO_NOSIGPIPE
	int flag = 1;
	if (handle != no_socket)
		setsockopt(handle, SOL_SOCKET, SO_NOSIGPIPE, (const char*)&flag, (socket_size)sizeof(flag));
#endif
	return handle;
}

/* Windows sockets are made without the overlapped flag, so a Logger with this handle as output can WriteFile to it. */
static socket_handle open_socket(int family, int type, int protocol)
{
#ifdef _WIN32
	return WSASocketW(family, type, protocol, 0, 0, 0);
#else
	return without_signal(socket(family, type, protocol));
#endif
}

/* Small writes (log lines of a resident server request) go out at once instead of waiting for the delayed ACK. */
static socket_handle sent_at_once(socket_handle handle)
{
	int flag = 1;
	setsockopt(handle, IPPROTO_TCP, TCP_NODELAY, (const char*)&flag, (socket_size)sizeof(flag));
	return handle;
}

static int ensure_started(void)
{
#ifdef _WIN32
	return InitOnceExecuteOnce(&startup, started, 0, 0);
#else
	return 1;
#endif
}

static int would_block(void)
{
#ifdef _WIN32
	return WSAGetLastError() == WSAEWOULDBLOCK;
#else
	return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINPROGRESS;
#endif
}

static int interrupted(void)
{
#ifdef _WIN32
	return WSAGetLastError() == WSAEINTR;
#else
	return errno == EINTR;
#endif
}

#ifndef _WIN32
static double clock_seconds(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}
#endif

/* Waits up to seconds until the socket can be read or written, 1 when it can. An fd_set of Windows is a list of handles,
   the one of the other systems has a bit for each handle below 1024 only, so they use poll. */
static int ready(socket_handle handle, int isWrite, double seconds)
{
	double wait = seconds > 0 ? (seconds < 1000000 ? seconds : 1000000) : 0;
#ifdef _WIN32
	fd_set asked, failed;
	FD_ZERO(&asked);
	FD_SET(handle, &asked);
	failed = asked;
	struct timeval limit = {(long)wait, (long)((wait - (long)wait) * 1000000)};
	return select(0, isWrite ? 0 : &asked, isWrite ? &asked : 0, isWrite ? &failed : 0, &limit) > 0;
#else
	double end = clock_seconds() + wait;
	struct pollfd asked = {handle, isWrite ? POLLOUT : POLLIN, 0};
	for (;;)
	{
		double left = end - clock_seconds();
		int answered = poll(&asked, 1, left > 0 ? (int)(left * 1000) + 1 : 0);
		if (answered > 0)
			return (asked.revents & POLLNVAL) == 0;
		if (answered == 0 || errno != EINTR)
			return 0;
	}
#endif
}

/* After a failed send or receive: 1 when a signal came between or the socket was only not ready and now is. */
static int again(socket_handle handle, int isWrite)
{
	return interrupted() || (would_block() && ready(handle, isWrite, 1000000));
}

/* A host with a zero byte inside would be looked up as the part before it, which is another one than its text says. */
static int is_host(double host)
{
	const char* name = strict_text(host);
	return name != 0 && strlen(name) == strict_text_size(host);
}

static int is_open(socket_handle handle)
{
	int type = 0;
	socket_size size = (socket_size)sizeof(type);
	return getsockopt(handle, SOL_SOCKET, SO_TYPE, (char*)&type, &size) == 0;
}

static int is_port(double port)
{
	return port >= 0 && port <= 65535 && port == (double)(int)port;
}

STRICT_EXPORT double Socket_Connect(double self, double host, double port)
{
	if (!is_port(port))
		return strict_fail("InvalidPort");
	if (!ensure_started())
		return strict_fail("SocketStartupFailed");
	char service[16];
	snprintf(service, sizeof(service), "%d", (int)port);
	struct addrinfo hints, *list = 0;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_INET;
	hints.ai_socktype = SOCK_STREAM;
	if (!is_host(host) || getaddrinfo(strict_text(host), service, &hints, &list) != 0 || list == 0)
		return strict_fail("HostNotFound");
	socket_handle handle = open_socket(list->ai_family, list->ai_socktype, list->ai_protocol);
	if (handle == no_socket)
	{
		freeaddrinfo(list);
		return strict_fail("SocketFailed");
	}
	if (connect(handle, list->ai_addr, (socket_size)list->ai_addrlen) != 0)
	{
		close_socket(handle);
		freeaddrinfo(list);
		return strict_fail("ConnectionFailed");
	}
	freeaddrinfo(list);
	return (double)sent_at_once(handle);
}

/* A server on all interfaces (other computers can connect) or on 127.0.0.1 only. A port in use fails, a restart
   right after closing works: Windows SO_REUSEADDR would let a second server bind the port, it only reuses exclusively. */
static double listening(double port, unsigned long host)
{
	if (!is_port(port))
		return strict_fail("InvalidPort");
	if (!ensure_started())
		return strict_fail("SocketStartupFailed");
	socket_handle handle = open_socket(AF_INET, SOCK_STREAM, 0);
	if (handle == no_socket)
		return strict_fail("SocketFailed");
	int reuse = 1;
#ifdef _WIN32
	setsockopt(handle, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&reuse, (socket_size)sizeof(reuse));
#else
	setsockopt(handle, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, (socket_size)sizeof(reuse));
#endif
	struct sockaddr_in address;
	memset(&address, 0, sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(host);
	address.sin_port = htons((unsigned short)(int)port);
	if (bind(handle, (struct sockaddr*)&address, (socket_size)sizeof(address)) != 0 || listen(handle, SOMAXCONN) != 0)
	{
		close_socket(handle);
		return strict_fail("ListenFailed");
	}
	return (double)handle;
}

STRICT_EXPORT double Socket_Listen(double self, double port)
{
	return listening(port, INADDR_ANY);
}

STRICT_EXPORT double Socket_Local(double self, double port)
{
	return listening(port, INADDR_LOOPBACK);
}

STRICT_EXPORT double Socket_Port(double self, double socket)
{
	if (handle_of(socket) == no_socket)
		return strict_fail("InvalidSocket");
	struct sockaddr_in address;
	socket_size size = sizeof(address);
	if (getsockname(handle_of(socket), (struct sockaddr*)&address, &size) != 0)
		return strict_fail("SocketAddressFailed");
	return ntohs(address.sin_port);
}

STRICT_EXPORT double Socket_Accept(double self, double server)
{
	if (handle_of(server) == no_socket)
		return strict_fail("InvalidSocket");
	socket_handle handle;
	do
		handle = without_signal(accept(handle_of(server), 0, 0));
	while (handle == no_socket && interrupted());
	if (handle == no_socket)
		return strict_fail("AcceptFailed");
	return (double)sent_at_once(handle);
}

STRICT_EXPORT double Socket_Waiting(double self, double server, double seconds)
{
	if (handle_of(server) == no_socket)
		return strict_fail("InvalidSocket");
	int isReady = ready(handle_of(server), 0, seconds);
	return isReady || is_open(handle_of(server)) ? isReady : strict_fail("InvalidSocket");
}

STRICT_EXPORT double Socket_Send(double self, double socket, double bytes)
{
	socket_handle handle = handle_of(socket);
	if (handle == no_socket)
		return strict_fail("InvalidSocket");
	size_t count = (size_t)strict_count(bytes);
	if (count == 0)
		return 0;
	int isBytes = strict_format(bytes) == 9;
	unsigned char* buffer = isBytes ? (unsigned char*)strict_data(bytes) : (unsigned char*)malloc(count);
	if (buffer == 0)
		return strict_fail("OutOfMemory");
	for (size_t index = 0; !isBytes && index < count; index++)
		buffer[index] = (unsigned char)(int)strict_number(bytes, index);
	size_t sent = 0;
	while (sent < count)
	{
		size_t left = count - sent < 1073741824 ? count - sent : 1073741824;
		int written = (int)send(handle, (const char*)buffer + sent, (int)left, MSG_NOSIGNAL);
		if (written < 0 && again(handle, 1))
			continue;
		if (written <= 0)
		{
			if (!isBytes)
				free(buffer);
			return strict_fail("SendFailed");
		}
		sent += (size_t)written;
	}
	if (!isBytes)
		free(buffer);
	return 0;
}

/* Waits for all count bytes, an Error when the connection ends before. The list of the last call is kept until the next
   one, the caller copies it right away. */
STRICT_EXPORT double Socket_Receive(double self, double socket, double count)
{
	static _Thread_local strict_numbers* result;
	socket_handle handle = handle_of(socket);
	if (handle == no_socket)
		return strict_fail("InvalidSocket");
	int wanted = (int)count;
	if (wanted < 0)
		return strict_fail("InvalidCount");
	if (wanted == 0)
	{
		static const strict_numbers nothing;
		return strict_numbers_result(&nothing);
	}
	unsigned char* buffer = (unsigned char*)malloc((size_t)wanted);
	if (buffer == 0)
		return strict_fail("OutOfMemory");
	int got = 0;
	while (got < wanted)
	{
		int read = (int)recv(handle, (char*)buffer + got, wanted - got, 0);
		if (read < 0 && again(handle, 0))
			continue;
		if (read <= 0)
		{
			free(buffer);
			return strict_fail("ReceiveFailed");
		}
		got += read;
	}
	size_t size = sizeof(strict_numbers) + sizeof(double) * (size_t)wanted;
	free(result);
	result = (strict_numbers*)malloc(size);
	if (result == 0)
	{
		free(buffer);
		return strict_fail("OutOfMemory");
	}
	result->count = wanted;
	for (int index = 0; index < wanted; index++)
		result->items[index] = (double)buffer[index];
	free(buffer);
	return strict_numbers_result(result);
}

STRICT_EXPORT double Socket_Pending(double self, double socket)
{
	if (handle_of(socket) == no_socket)
		return strict_fail("InvalidSocket");
	int count = 0;
#ifdef _WIN32
	u_long value = 0;
	if (ioctlsocket(handle_of(socket), FIONREAD, &value) != 0)
		return strict_fail("PendingFailed");
	count = (int)value;
#else
	if (ioctl(handle_of(socket), FIONREAD, &count) != 0)
		return strict_fail("PendingFailed");
#endif
	return (double)count;
}

STRICT_EXPORT double Socket_Close(double self, double socket)
{
	if (handle_of(socket) != no_socket)
		close_socket(handle_of(socket));
	return 0;
}

static volatile double watched_client, watched_seconds;

/* A closed connection can be read at once and gives nothing. */
static int is_gone(socket_handle handle)
{
	char byte;
	if (handle == no_socket || !ready(handle, 0, 0))
		return 0;
	int got = (int)recv(handle, &byte, 1, MSG_PEEK);
	return got == 0 || (got < 0 && !would_block() && !interrupted());
}

/* Ends the process, with its tools and tests like at the limit of a command, when the watched client stays away. */
static void watch_client(void)
{
	double last = 0, away = 0;
	for (;;)
	{
#ifdef _WIN32
		Sleep(200);
#else
		usleep(200000);
#endif
		double client = watched_client;
		away = client > 0 && client == last && is_gone(handle_of(client)) ? away + 0.2 : 0;
		last = client;
		if (away < watched_seconds || away == 0 || client != watched_client)
			continue;
		fprintf(stderr, "The client of this request is gone for %g s, the server ends\n", watched_seconds);
#ifdef _WIN32
		TerminateProcess(GetCurrentProcess(), 1);
#else
		_exit(1);
#endif
	}
}

#ifdef _WIN32
static INIT_ONCE watching = INIT_ONCE_STATIC_INIT;
static DWORD WINAPI watcher(void* argument)
{
	watch_client();
	return 0;
}
static BOOL CALLBACK start_watcher(PINIT_ONCE once, PVOID argument, PVOID* context)
{
	HANDLE thread = CreateThread(0, 65536, watcher, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0);
	return thread && CloseHandle(thread);
}
#else
static pthread_once_t watching = PTHREAD_ONCE_INIT;
static int is_watching;
static void* watcher(void* argument)
{
	watch_client();
	return 0;
}
static void start_watcher(void)
{
	pthread_t thread;
	is_watching = pthread_create(&thread, 0, watcher, 0) == 0 && pthread_detach(thread) == 0;
}
#endif

/* The process works for this client alone: it ends when the client is gone for so many seconds. 0 is no client. */
STRICT_EXPORT double Socket_EndWithout(double self, double client, double seconds)
{
	watched_seconds = seconds;
	watched_client = client;
	if (handle_of(client) == no_socket)
		return 0;
#ifdef _WIN32
	return InitOnceExecuteOnce(&watching, start_watcher, 0, 0) ? 0 : strict_fail("WatcherNotStarted");
#else
	pthread_once(&watching, start_watcher);
	return is_watching ? 0 : strict_fail("WatcherNotStarted");
#endif
}

static int set_nonblocking(socket_handle handle, int enabled)
{
#ifdef _WIN32
	u_long mode = enabled ? 1 : 0;
	return ioctlsocket(handle, FIONBIO, &mode) == 0;
#else
	int flags = fcntl(handle, F_GETFL, 0);
	if (flags < 0)
		return 0;
	if (enabled)
		flags |= O_NONBLOCK;
	else
		flags &= ~O_NONBLOCK;
	return fcntl(handle, F_SETFL, flags) == 0;
#endif
}

/* Windows tries a refused port of this computer again for 2 s, the other systems fail at once. */
static void refuse_at_once(socket_handle handle, const struct sockaddr* address)
{
#ifdef _WIN32
	if (ntohl(((const struct sockaddr_in*)address)->sin_addr.s_addr) >> 24 != 127)
		return;
	TCP_INITIAL_RTO_PARAMETERS once = {TCP_INITIAL_RTO_UNSPECIFIED_RTT, TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS};
	DWORD size = 0;
	WSAIoctl(handle, SIO_TCP_INITIAL_RTO, &once, sizeof(once), 0, 0, &size, 0, 0);
#endif
}

/* Connect, but give up after seconds instead of waiting for the system timeout. Unlike Connect a refused port of
   this computer fails at once, also when its server has a full queue (200 on Windows). */
STRICT_EXPORT double Socket_Try(double self, double host, double port, double seconds)
{
	if (!is_port(port) || seconds < 0)
		return strict_fail("InvalidPort");
	if (!ensure_started())
		return strict_fail("SocketStartupFailed");
	char service[16];
	snprintf(service, sizeof(service), "%d", (int)port);
	struct addrinfo hints, *list = 0;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_INET;
	hints.ai_socktype = SOCK_STREAM;
	if (!is_host(host) || getaddrinfo(strict_text(host), service, &hints, &list) != 0 || list == 0)
		return strict_fail("HostNotFound");
	socket_handle handle = open_socket(list->ai_family, list->ai_socktype, list->ai_protocol);
	if (handle == no_socket || !set_nonblocking(handle, 1))
	{
		if (handle != no_socket)
			close_socket(handle);
		freeaddrinfo(list);
		return strict_fail("SocketFailed");
	}
	refuse_at_once(handle, list->ai_addr);
	int connected = connect(handle, list->ai_addr, (socket_size)list->ai_addrlen) == 0;
	if (!connected && !would_block())
	{
		close_socket(handle);
		freeaddrinfo(list);
		return strict_fail("ConnectionFailed");
	}
	freeaddrinfo(list);
	if (!connected)
	{
		if (!ready(handle, 1, seconds))
		{
			close_socket(handle);
			return strict_fail("ConnectionFailed");
		}
		int code = 0;
		socket_size size = sizeof(code);
		getsockopt(handle, SOL_SOCKET, SO_ERROR, (char*)&code, &size);
		if (code != 0)
		{
			close_socket(handle);
			return strict_fail("ConnectionFailed");
		}
	}
	set_nonblocking(handle, 0);
	return (double)sent_at_once(handle);
}

/* UDP socket on every interface, so a StrictGen can shout and hear on the local network. Shared on purpose: every
   program on this computer that opened the beacon port hears each broadcast. */
STRICT_EXPORT double Socket_Beacon(double self, double port)
{
	if (!is_port(port))
		return strict_fail("InvalidPort");
	if (!ensure_started())
		return strict_fail("SocketStartupFailed");
	socket_handle handle = open_socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
	if (handle == no_socket)
		return strict_fail("SocketFailed");
	int reuse = 1;
	int broadcast = 1;
	setsockopt(handle, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, (socket_size)sizeof(reuse));
	setsockopt(handle, SOL_SOCKET, SO_BROADCAST, (const char*)&broadcast, (socket_size)sizeof(broadcast));
	struct sockaddr_in address;
	memset(&address, 0, sizeof(address));
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_ANY);
	address.sin_port = htons((unsigned short)(int)port);
	if (bind(handle, (struct sockaddr*)&address, (socket_size)sizeof(address)) != 0 || !set_nonblocking(handle, 1))
	{
		close_socket(handle);
		return strict_fail("ListenFailed");
	}
	return (double)handle;
}

static double told(socket_handle beacon, struct sockaddr_in* address, double bytes)
{
	if (beacon == no_socket)
		return strict_fail("InvalidSocket");
	size_t count = (size_t)strict_count(bytes);
	unsigned char* buffer = count == 0 ? 0 : (unsigned char*)malloc(count);
	if (count > 0 && buffer == 0)
		return strict_fail("OutOfMemory");
	for (size_t index = 0; index < count; index++)
		buffer[index] = (unsigned char)(int)strict_number(bytes, index);
	int sent = (int)sendto(beacon, (const char*)buffer, (int)count, MSG_NOSIGNAL, (struct sockaddr*)address,
		(socket_size)sizeof(*address));
	free(buffer);
	return sent < 0 ? strict_fail("SendFailed") : 0;
}

STRICT_EXPORT double Socket_Tell(double self, double beacon, double host, double port, double bytes)
{
	if (!is_port(port))
		return strict_fail("InvalidPort");
	struct sockaddr_in address;
	memset(&address, 0, sizeof(address));
	address.sin_family = AF_INET;
	address.sin_port = htons((unsigned short)(int)port);
	if (!is_host(host) || inet_pton(AF_INET, strict_text(host), &address.sin_addr) != 1)
		return strict_fail("HostNotFound");
	return told(handle_of(beacon), &address, bytes);
}

STRICT_EXPORT double Socket_Shout(double self, double beacon, double port, double bytes)
{
	if (!is_port(port))
		return strict_fail("InvalidPort");
	struct sockaddr_in address;
	memset(&address, 0, sizeof(address));
	address.sin_family = AF_INET;
	address.sin_port = htons((unsigned short)(int)port);
	address.sin_addr.s_addr = htonl(INADDR_BROADCAST);
	return told(handle_of(beacon), &address, bytes);
}

/* One datagram with all its bytes, or an empty text when nothing is waiting. "sender-ip\\tbody". The text of the last call
   is kept for its thread until the next one, the caller copies it right away. */
STRICT_EXPORT double Socket_Hear(double self, double beacon)
{
	static _Thread_local strict_sized_text* heard;
	const size_t largest = 65536;
	if (handle_of(beacon) == no_socket)
		return strict_fail("InvalidSocket");
	if (heard == 0)
		heard = (strict_sized_text*)malloc(sizeof(strict_sized_text) + INET_ADDRSTRLEN + 2 + largest);
	if (heard == 0)
		return strict_fail("OutOfMemory");
	char* body = heard->data + INET_ADDRSTRLEN + 1;
	struct sockaddr_in sender;
	socket_size size = sizeof(sender);
	int got = (int)recvfrom(handle_of(beacon), body, (int)largest, 0, (struct sockaddr*)&sender, &size);
	if (got < 0)
		return would_block() ? strict_text_result("") : strict_fail("ReceiveFailed");
	inet_ntop(AF_INET, &sender.sin_addr, heard->data, INET_ADDRSTRLEN);
	size_t head = strlen(heard->data);
	heard->data[head] = '\t';
	memmove(heard->data + head + 1, body, (size_t)got);
	heard->size = head + 1 + (size_t)got;
	heard->data[heard->size] = 0;
	return strict_sized_result(heard);
}
