#pragma once
// where the program keeps what it downloads and what is set in it: in its own folder, so that a drive with room is chosen by where the program lies

#include <filesystem>
#include <vector>

std::filesystem::path fs_get_program_path();
// the folder of the program, "" where no file can be written, as after an install by the system's administrator
std::filesystem::path fs_get_program_folder();
// folders of downloaded models: the first takes new ones, the others are those of earlier versions, whose files are still used. $LLAMA_CACHE, when set, is the only one
std::vector<std::filesystem::path> fs_get_download_folders();
