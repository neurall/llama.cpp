#pragma once
// fork: the model files of some folders, for a chat (mls): what each one is, its size and a short name that loads it (olm. text)

#include <map>
#include <string>
#include <vector>

struct listed_model {
    std::string type;    // a group of the list: "Text", "Speech" ...
    std::string name;    // of the file, without its ending and the number of a shard
    std::string acronym; // its short name: no word of a language, and no other has it
    std::string path;    // the value of -m or --lora: more files behind commas
    std::string missing; // a picture model whose other files do not lie beside it, "" = complete
    unsigned long long size = 0; // of all its files
    bool clips = false;          // a picture model that makes clips
    unsigned long long draft = 0; // of the largest draft beside a text model that fits it: one at a time is loaded
};

// folders with commas between them, also a folder that has one in its name
std::vector<std::string> model_folders(const std::string & list);
// both lists in one, each folder once
std::string folders_joined(const std::string & a, const std::string & b);
// those that are folders, as full paths with commas between them
std::string folders_there(const std::vector<std::string> & named);
// where the names of a chat are looked up: those folders, without any the start folder, every "models" folder from there up to the root and the one that a chat downloads into
// every folder "models" in the folder "from" and above it, the nearest first
std::vector<std::string> models_up(const std::string & from);
// the folders that config.ini names for single models: [q4] path = /other/disk/qwen4, several behind commas. After models_config_use they are looked in too
std::vector<std::string> models_config_folders(const std::string & file);
void models_config_use(const std::string & file);
// a key above its sections: dl = PROGRAM fetches a file, dlv = PROGRAM a clip. "": it is not there
std::string models_config_value(const std::string & file, const std::string & key);
std::vector<std::string> model_folders_looked(const std::string & list, const std::vector<std::string> & downloads, const std::string & from = ".");

// bytes of a file with all its shards
unsigned long long models_file_size(const std::string & path);

// every model under the folders, by type and then by size. What was read once is kept until the file changes
std::vector<listed_model> models_find(const std::vector<std::string> & folders);
// the text model of this file name among all files of the models that are here, "" = none: several picture models read the same one, which is not downloaded again.
// listed: the name comes from the shipped list, whose GGUF names are used once: then a network is found too
// a file that the shipped list names, by its name anywhere in the folders. "": not there, or a name that files of many models have
std::string models_file_here(const std::vector<std::string> & folders, const std::string & file);
std::string models_text_here(const std::vector<listed_model> & there, const std::string & file, bool listed = false);

// how well a projector fits a text model, 0 = not: it names the model itself, lies beside it, or its file or folder has the same name. Always of the same width
struct model_side {
    std::string name, folder;
    long long width;
    std::string of; // the model that the projector's file names
};
int eyes_points(const model_side & text, const model_side & eyes);

// gives each that has none its acronym
void models_name(std::vector<listed_model> & models);
// the name of a file as it is spoken, "Qwen3.6-35B-A3B-UD-Q4_K_M" -> "Qwen3.6 35B A3B"
std::string models_title(std::string file);
// the same for a file that is here: when its name says nothing, what is inside it or its folder
std::string models_title_of(const std::string & name, const std::string & path);

// the models a word means: the acronym itself, else the acronyms that begin with it, else the names that hold it. loras: among the LoRAs, else among the others
std::vector<listed_model> models_meant(const std::vector<listed_model> & models, const std::string & word, bool loras);

// Files a chat loaded from the web, in models.ini of the folder they lie in. Their names stay as they are when other models come:
//   [pixel]
//   lora = /models/pixel-art-xl.safetensors
//   ; url = https://...
struct named_model {
    std::string acronym;
    bool lora = false;
    std::vector<std::string> files, urls; // one address for each file, "" for a file that was here
    std::string type;                     // what it is, as in listed_model: only in the list of known models
    std::vector<std::string> also;        // more names for it: fl3 for flux3
    std::string oai, token, model;        // or a model of another server that speaks as OpenAI's: its address up to /v1, what it lets in, its name there
    std::string reads;                    // the kinds of files that it is given, the usual one first: "mp4 glb"; "" = as its type says
    std::vector<std::string> needs;       // other entries of the list whose files it needs too
    bool cpu = false;                     // small enough for the CPU: it takes nothing of the cards, and leaves the RAM a few seconds after its last answer
    std::string usual;                    // what it does by itself, as GET /moe/defaults answers, for the time before its files are here
    std::string licence;                  // of its own files, each once: NAME | ADDRESS ; NAME | ADDRESS
    std::string title;                    // for people: the comment above it up to its first comma
    unsigned long long size = 0;          // of its files, as that comment says
};
// [licence] in models.ini: minimax-h3 = MiniMax H3 Community | https://... | Not allowed in the EU. The key is a part of the file's address or path
struct model_licence {
    std::string key, name, url;
    std::string limit; // what it does not allow, "" = nothing that the list names
};
std::vector<model_licence> models_licences(const std::string & file);
bool models_on_cpu(const std::string & files); // cpu = 1 stands at the model of these files in the list
// the licences of these files or addresses, each once; a file that no key fits adds none. The longest key wins
std::vector<model_licence> licences_of(const std::vector<model_licence> & table, const std::vector<std::string> & files);
std::string licences_line(const std::vector<model_licence> & licences); // "Research only: SUPIR, Apache 2.0"
std::string licence_repo(const std::string & url);                       // OWNER/NAME of an address of huggingface.co, "" = another
// of a model that the table does not know: by its tags on huggingface.co
model_licence licence_of_tags(const std::string & repo, const std::string & licence, const std::string & name, const std::string & link);
// the same, but a copy of a model whose owner bars countries or uses keeps that licence, whatever its page says. bases: the models it names as its origin, OWNER/NAME
model_licence licence_of_copy(const std::vector<model_licence> & table, const model_licence & told, const std::string & url, const std::vector<std::string> & bases);
bool licence_free(const model_licence & l); // free for any use in any country: only such files are loaded from the web without the user
std::string licences_named(const std::vector<model_licence> & licences); // as named_model::licence
// the answer for files that are not loaded: the licence, then the name that each has in the folder of the models, as a link to it
struct held_file { model_licence licence; std::string url, path; };
std::string licence_held_text(const std::string & name, const std::vector<held_file> & files);
std::vector<named_model> models_ini_read(const std::string & folder);
// of the files that are here, the one that a list means by a path that does not exist, "" = none or more than one
std::string models_moved_file(const std::string & gone, const std::vector<std::string> & here);
// does it say what it is given? outputs: what it can make, file: its first. One with a template for a chat makes text too: the list tells that it is there to speak
bool models_speak(const std::vector<std::string> & outputs, const std::string & file, const std::vector<named_model> & known);
std::vector<named_model> models_ini_file(const std::string & file);
std::vector<std::string> models_needed(const std::string & file, const std::string & name); // the addresses of this entry and of what it needs, also of one without a type
std::vector<named_model> models_known(const std::string & file); // models.ini beside the program: names with addresses
void models_known_use(std::vector<named_model> known);           // from now on a model that is here has the name it has in that list
// [alias] in models.ini: the model behind the name of a task, rmb = brn2. The first of these files that has a name wins
void models_alias_use(const std::vector<std::string> & files);
const std::map<std::string, std::string> & models_aliases();
std::string models_alias(const std::string & word); // rmb -> brn2, any other word stays
std::string models_known_name(const std::string & word);          // fl3 -> flux3, any other word stays
void models_ini_add(const std::string & folder, const named_model & entry);
bool models_ini_drop(const std::string & folder, const std::string & acronym); // the entry of a remote model, false: there is none
// a list with another name for a model or a task: its heading, [alias], needs and its speeds. Everything else stays letter by letter
std::string models_ini_renamed(const std::string & text, const std::string & old, const std::string & now);
// lists: the user's own, the shipped one last. A shipped model keeps its heading there and gets "now = old" in [alias] of models.ini in the folder; any other its new heading, or an entry when no list names it: then file is its file
void models_rename(std::vector<std::string> lists, const std::string & folder, const std::string & old, const std::string & now, const std::string & file);
std::map<std::string, std::string> models_own_names(const std::vector<std::string> & lists); // [alias] of the user's lists without the tasks of the shipped one: cut = brn2, the list shows cut alone
// [speed HARDWARE] in models.ini: how fast a model was the last time on such a computer, and the rates of its memory and links, ram = 144 GB/s. sd = 2s for one output, q36 = 3100 i/s 80 o/s for a text model.
// People share these files, so each computer has a table of its own and reads no other
// "2x RTX 3090 24 GB 4x16, Ryzen Threadripper PRO 3975WX 4 CCD, 256 GB 8ch DDR4 3200, Linux". 4x16: PCIe 4.0 with 16 lanes. memory: memory_line() of server-hardware-fork.h, "" = from ram, the GiB that the system sees, a little less than is installed
std::string models_hardware(const std::vector<struct card_memory> & cards, std::string cpu, int dies, const std::string & memory, double ram);
std::map<std::string, std::string> models_speeds(const std::string & file, const std::string & hardware);
// numbers that are 0 were not measured: the older ones stay. "" = nothing was measured
std::string models_speed_text(const std::string & before, double seconds, double read, double written);
void models_speed_set(const std::string & folder, const std::string & hardware, const std::string & name, double seconds, double read, double written, const std::map<std::string, double> & gbs = {}); // gbs: ssd, ram, pcie1

// a name for a file that comes, beside those that are there
std::string models_new_name(std::vector<listed_model> there, const std::string & file, bool lora);

// what a list of files and of whole models (their files behind commas) loads: several text models, or one network with all that is beside it. The LoRAs apart
struct models_given {
    std::vector<std::string> models, loras;
};
models_given models_group(const std::vector<std::string> & items);

// the files of a text model without the projector it sees with, "" when it has none
std::string models_blind(const std::string & files);

// entries of a list whose files are here now: a LoRA among them gets an entry by itself
std::vector<named_model> models_entries(const std::vector<named_model> & entries, const std::vector<listed_model> & there);

// the place of an address in the folder: where it was loaded to before, else the name of the file, with a number when another address has that one
std::string models_place(const std::string & folder, const std::vector<named_model> & known, const std::string & url, const std::string & file);

struct card_memory {
    std::string name;
    double free, all; // GiB
    std::string device, bus, slot; // CUDA0, 0000:41:00.0, x16g4
    double gbs = 0; // GB/s measured by a model that runs
    double busy = -1; // percent, -1 = not told
};
std::string link_name(const std::string & slot, double gbs); // "PCIe 4.0 x16, 31.5 GB/s, 26.4 measured"
std::vector<card_memory> cards_of(const std::string & said); // what --list-devices prints; a card once, by the first backend that has it

// one line for each: type as a heading, then size, acronym and path
// where a model stands in a list for people: text, pictures, clips, sound, objects, then the helpers; in a group the best known first, [popular] in models.ini
struct shown_at { size_t group, known; std::string title; };
std::string models_profiles(const std::string & name); // its settings for several uses, [profiles] in models.ini: {"code": {"temperature": 0.6}}, {} when none are known
shown_at models_shown_at(const std::string & type, const std::string & name); // name: all that is known of it, its title and the name of its file
std::string models_table(std::vector<listed_model> models);
