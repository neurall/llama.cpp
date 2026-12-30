#pragma once
// fork: where this machine keeps its certificates. An OpenSSL linked into the program looks in the folder of the machine that built it, which no user has: every https
// download failed ("no connection"). Pure: tests/test-server-models-list-fork.cpp.
#include <string>

// "": the user named a file or folder, or none of the known places holds one
template <typename Exists> std::string ca_file_fork(const char * file_env, const char * dir_env, Exists exists) {
    if ((file_env && *file_env) || (dir_env && *dir_env)) { return ""; }
    for (const char * p : { "/etc/ssl/certs/ca-certificates.crt",                    // Debian, Ubuntu, Arch
                            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",     // Fedora, RHEL
                            "/etc/pki/tls/certs/ca-bundle.crt",                      // older RHEL
                            "/etc/ssl/ca-bundle.pem",                                // openSUSE
                            "/etc/ssl/cert.pem" }) {                                 // Alpine
        if (exists(p)) { return p; }
    }
    return "";
}
