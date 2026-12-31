#pragma once

#include <regex>
#include <string>

// The two texts of a prompt for music: what it is like, and its lyrics. The lyrics begin at the first line that starts with "[", or at the name of a part of a song
// inside a line, as in "slow jazz [Verse 1] it rains / all day": a command that a text model writes has one line, there " / " ends a line of the lyrics
struct music_texts { std::string about, lyrics; };

inline music_texts music_parts_of(const std::string & prompt) {
    static const std::regex begin("(^|\n)[ \t]*\\[|\\[(intro|verse|pre-?chorus|chorus|refrain|hook|bridge|outro|instrumental)\\b", std::regex::icase);
    auto trimmed = [](const std::string & s) {
        const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    std::smatch m;
    const size_t at = std::regex_search(prompt, m, begin) ? (size_t) m.position(0) : prompt.size();
    const std::string lyrics = std::regex_replace(std::regex_replace(trimmed(prompt.substr(at)), std::regex(" / "), "\n"), std::regex("\\][ \t]+"), "]\n");
    return { trimmed(prompt.substr(0, at)), lyrics.empty() ? "[Instrumental]" : lyrics };
}

// as ACE-Step 1.5 reads them
inline music_texts music_texts_of(const std::string & prompt, int seconds) {
    const std::string end = "<|endoftext|>";
    const auto [caption, lyrics] = music_parts_of(prompt);
    return {
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n" + caption +
            "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: " + std::to_string(seconds) + " seconds\n" + end + "\n" + end,
        "# Languages\nunknown\n\n# Lyric\n" + lyrics + end + end,
    };
}

// as YuE 2 and MiniMax Music 3 read them. A prompt that has this form already stays as it is
inline std::string music_song_of(const std::string & prompt) {
    if (prompt.compare(0, 6, "[Tags]") == 0) {
        return prompt;
    }
    const auto parts = music_parts_of(prompt);
    return "[Tags]\n" + parts.about + "\n[Lyrics]\n" + parts.lyrics;
}
