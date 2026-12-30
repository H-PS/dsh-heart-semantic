"""Local retrieval cues for an already authorized RelationshipBook excerpt."""
import re

REVIEW_ID = "relationship.review"

# A topic-free follow-up can continue the conversation. A question with its
# own subject needs a cue in the approved excerpt, not in earlier messages.
_FOLLOW_UP = re.compile(r"(?:那|然后|后来|现在|今天|明天|昨天)呢[?？]?")
_ABOUT_US = re.compile(r"(?:我们|咱俩|你[和跟]我|我[和跟]你)(?:俩|之间)?(?:是|算|的)?什么关系")
_COMMON = re.compile(r"我们|你们|他们|咱们|咱俩|你[和跟]我|我[和跟]你|大家|一起|经常|总是|平时|"
                     r"每次|每周末?|每天|周末|今天|明天|昨天|现在")
_WORDS = re.compile(r"([\u3400-\u9fff]+)|([^\W\d_\u3400-\u9fff]+)")
_STOP = frozenset("the and for with that are was our you from have together every often usually".split())


def _terms(text):
    for match in _WORDS.finditer(text):
        han, word = match.groups()
        if han:
            for part in _COMMON.split(han):
                for index in range(len(part) - 1):
                    yield part[index:index + 2]
        elif len(word) >= 3 and word not in _STOP:
            yield word


def relevant(current, excerpt):
    """Normalized surface cues may withhold a profile, never establish a fact."""
    if _FOLLOW_UP.fullmatch(current) or _ABOUT_US.search(current):
        return True
    terms = set(_terms(excerpt))
    return any(term in terms for term in _terms(current))
