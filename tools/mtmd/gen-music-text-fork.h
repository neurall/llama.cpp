#pragma once

#include <algorithm>
#include <string>

// The two texts that ACE-Step 1.5 reads for one prompt: what the music is like, and its lyrics. The lyrics begin at the first line that starts with "[", as in [Verse 1]
struct music_texts { std::string about, lyrics; };

inline music_texts music_texts_of(const std::string & prompt, int seconds) {
    auto trimmed = [](const std::string & s) {
        const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    size_t at = 0;
    while (at < prompt.size() && prompt[std::min(prompt.find_first_not_of(" \t", at), prompt.size() - 1)] != '[') {
        const size_t end = prompt.find('\n', at);
        at = end == std::string::npos ? prompt.size() : end + 1;
    }
    const std::string caption = trimmed(prompt.substr(0, at)), lyrics = trimmed(prompt.substr(at)), end = "<|endoftext|>";
    return {
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n" + caption +
            "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: " + std::to_string(seconds) + " seconds\n" + end + "\n" + end,
        "# Languages\nunknown\n\n# Lyric\n" + (lyrics.empty() ? "[Instrumental]" : lyrics) + end + end,
    };
}
