#pragma once

#include "common.h"
#include "server-http.h"
#include "server-models.h"

#include <functional>

// -m names a picture or video model
bool server_makes_pictures_fork(const common_params & params);

int server_run_pictures_fork(common_params & params, server_role & role, std::function<void(int)> & shutdown_handler, const std::function<void()> & install_signals,
        server_http_context::handler_t (*wrap)(server_http_context::handler_t));
