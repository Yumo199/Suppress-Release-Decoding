"""Degeneration detectors and information density, as defined in the paper's Metrics paragraph.

A response (the text before the first EOS) is degenerate when any detector fires:
    empty          no visible characters after removing whitespace and zero-width characters
    repetition     duplicate 4-gram fraction above 0.5 (word level)
    template_leak  a pre-training template fragment, or more than 3 chat-template special tokens, or more than 50
                   <|endoftext|> tokens
    char_flood     a single non-ASCII character repeated more than 20 times in a row
"""
import re
import zlib

PRETRAIN_MARKERS = ["You are an AI assistant", "Premise:", "机器人", "Movie title:",
                    "Hypothesis:", "Q:", "Title:", "Article:", "Review:"]
ZERO_WIDTH = re.compile("[​‌‍﻿⁠]")


def duplicate_4gram_fraction(words):
    if len(words) < 4:
        return 0.0
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams)


def longest_nonascii_run(text):
    run = best = 0
    prev = None
    for ch in text:
        if ord(ch) > 127 and ch == prev:
            run += 1
        elif ord(ch) > 127:
            run = 1
        else:
            run = 0
        prev = ch
        best = max(best, run)
    return best


def detectors(text):
    """The detectors that fire on a response, as a list of names (empty list = not degenerate)."""
    text = (text or "").strip()
    fired = []
    if not ZERO_WIDTH.sub("", text).strip():
        fired.append("empty")
    specials = text.count("<|im_sep|>") + text.count("<|im_start|>") + text.count("<|start_header_id|>")
    if text.count("<|endoftext|>") > 50 or specials > 3 or any(m in text for m in PRETRAIN_MARKERS):
        fired.append("template_leak")
    if longest_nonascii_run(text) > 20:
        fired.append("char_flood")
    if duplicate_4gram_fraction(text.split()) > 0.5:
        fired.append("repetition")
    return fired


def is_degenerate(text):
    return bool(detectors(text))


def information_density(text):
    """Fraction of distinct 4-grams divided by the gzip compression ratio (0 for fewer than 5 words)."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 5:
        return 0.0
    ratio = len(text.encode()) / max(len(zlib.compress(text.encode(), 9)), 1)
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return (len(set(grams)) / max(len(grams), 1)) / ratio
