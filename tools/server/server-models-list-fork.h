#pragma once
// fork: the model files of some folders, for a chat (.. models ..): what each one is, its size and a short name that loads it (.. olmoe .. text)

#include <string>
#include <vector>

struct listed_model {
    std::string type;    // a group of the list: "Text", "Speech" ...
    std::string name;    // of the file, without its ending and the number of a shard
    std::string acronym; // the shortest begin of the name that no other has
    std::string path;    // the value of -m or --lora: more files behind commas
    std::string missing; // a picture model whose other files do not lie beside it, "" = complete
    unsigned long long size = 0; // of all its files
};

// folders with commas between them, also a folder that has one in its name
std::vector<std::string> model_folders(const std::string & list);

// every model under the folders, by type and then by size. What was read once is kept until the file changes
std::vector<listed_model> models_find(const std::vector<std::string> & folders);

// gives each its acronym
void models_name(std::vector<listed_model> & models);

// the models a word means: the acronym itself, else the acronyms that begin with it, else the names that hold it. loras: among the LoRAs, else among the others
std::vector<listed_model> models_meant(const std::vector<listed_model> & models, const std::string & word, bool loras);

// one line for each: type as a heading, then size, acronym and path
std::string models_table(const std::vector<listed_model> & models);
