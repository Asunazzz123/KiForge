"""Chapter starts and exercise regions in the nine local editions (1-based PDF pages).

Each tuple is (chapter start, first exercise page) with zero if no end-of-chapter
exercises. The end of an exercise region is the next chapter, unless overridden.
Checking the editions' hashes is mandatory before using this page map.
"""
from bisect import bisect_right

LAYOUT = {
    "stein_fourier": [(18,40),(46,75),(86,104),(117,137),(146,178),(192,224),
                      (235,253),(258,292),(298,0),(315,0)],
    "stein_complex": [(20,43),(51,83),(90,122),(130,146),(153,172),(178,193),
                      (200,218),(224,267),(280,297),(302,328),(337,360),(363,0),(384,0)],
    "rudin_principles_retyped": [(13,32),(34,51),(55,84),(88,102),(106,116),(122,140),
                                 (144,165),(171,195),(202,237),(242,285),(294,325),(328,0)],
    "rudin_real_complex": [(18,44),(46,70),(74,84),(89,105),(108,125),(129,145),(148,169),
                           (173,187),(191,206),(209,240),(244,262),(266,277),(279,289),
                           (291,306),(311,328),(332,345),(348,365),(369,382),(384,396),(399,407),
                           (408,0),(410,0)],
    "zhou_shibian": [(20,72),(83,113),(121,144),(150,208),(220,260),(267,308),(313,0),(326,0)],
    "cheng_shifenxi": [(21,74),(85,154),(171,234),(245,318),(329,369),(376,407),(415,450),(459,0)],
    "zhang_bianfen": [(12,0),(24,37),(40,52),(54,69),(72,84),(86,101),(102,114),(118,133),
                       (136,149),(150,166),(168,180),(182,196),(198,213),(214,228),(230,0),
                       (246,0),(262,0),(278,0),(294,0),(306,0),(322,0)],
    "liao_fufenxi": [(8,16),(18,33),(36,51),(55,82),(86,106),(110,126),(129,139),(142,154),(156,0)],
    "rudin_shuxuefenxi": [(6,23),(26,41),(46,72),(78,90),(96,105),(112,128),(134,153),
                           (160,182),(190,221),(228,267),(280,307),(310,0)],
}
ZHOU_END = {72:76,113:115,144:146,208:213,260:263,308:309}
APPENDIX = {"stein_fourier":9, "stein_complex":11, "rudin_real_complex":21, "zhou_shibian":7}


def region(slug, page):
    layout = LAYOUT[slug]
    chapter = bisect_right([start for start, _ in layout], page)
    if not chapter or chapter == len(layout):
        return "", "outside"
    _, exercises = layout[chapter-1]
    name = f"Chapter {chapter}" if slug.startswith(("stein", "rudin_")) and slug != "rudin_shuxuefenxi" else (
        f"第{chapter}讲" if slug == "zhang_bianfen" else f"第{chapter}章")
    if chapter >= APPENDIX.get(slug, 999):
        name = "Appendix " + chr(ord("A") + chapter - APPENDIX[slug])
    if exercises and exercises <= page and (slug != "zhou_shibian" or page <= ZHOU_END[exercises]):
        return name, "mixed" if slug == "cheng_shifenxi" else "exercise"
    return name, "body"
