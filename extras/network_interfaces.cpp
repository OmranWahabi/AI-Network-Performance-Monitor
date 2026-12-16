#include <iostream>
#include <ifaddrs.h>
#include <arpa/inet.h>

int main() {
    struct ifaddrs* interfaces;

    if (getifaddrs(&interfaces) == -1)
        return 1;

    for (auto* i = interfaces; i; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET)
            continue;

        auto* addr = (sockaddr_in*)i->ifa_addr;
        char ip[INET_ADDRSTRLEN];

        if (inet_ntop(AF_INET, &addr->sin_addr, ip, sizeof(ip)))
            std::cout << i->ifa_name << ": " << ip << "\n";
    }

    freeifaddrs(interfaces);
    return 0;
}
