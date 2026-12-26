"""Generate the tiny deterministic offline corpus (no network/dependencies)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

english = (
    "Building a reliable language model begins with careful data curation. A useful pipeline records where every document came from, "
    "extracts the main content, identifies its language, removes private information, and checks for repeated text. Engineers should "
    "inspect samples after every stage because aggregate counts can hide systematic failures. High quality data is not merely long "
    "text: it should contain understandable sentences, relevant context, and diverse subjects. Evaluation requires separate validation "
    "and test sets, exact and approximate duplicate detection, and clear reporting of retention rates. When a filter removes most "
    "examples, reviewers should compare accepted and rejected documents before adjusting thresholds. Reproducible configurations, "
    "stable random seeds, content checksums, and versioned tokenizers make later experiments easier to trust."
)
records = [
    {"id": "overview", "source": "demo", "url": "https://example.test/overview", "text": english},
    {"id": "overview-copy", "source": "mirror", "url": "https://example.test/mirror", "text": english},
    {"id": "overview-near", "source": "mirror", "url": "https://example.test/near", "text": english.replace("reliable", "dependable")},
    {"id": "contact", "source": "demo", "url": "https://example.test/contact", "text": english + " Contact the coordinator at dataset@example.test or call (212) 555-0199. The staging server is 192.0.2.25 and access details are listed there."},
    {"id": "spam", "source": "demo", "url": "https://example.test/spam", "text": "BUY NOW!!! " * 80},
    {"id": "chinese", "source": "demo", "url": "https://example.test/zh", "text": "构建可靠的语言模型需要从仔细的数据整理开始。数据管线应记录每个文档的来源，提取正文，识别语言，并移除个人信息。工程师需要检查每个阶段保留和删除的样本，因为总体数量可能掩盖系统性错误。高质量数据不只是篇幅很长，而应包含容易理解的句子和多样化的主题。评估需要独立的验证集与测试集，还需要检测完全重复和近似重复的文档。可复现的配置、固定随机种子和内容校验和能够让后续实验更值得信任。"},
    {"id": "short", "source": "demo", "url": "https://example.test/short", "text": "Too short."},
]
topics = [
    ("science", "Scientific research depends on transparent methods and reproducible measurements. Researchers describe their assumptions, compare alternative explanations, and share evidence so that others can evaluate the conclusions. A careful experiment controls relevant variables and reports uncertainty rather than presenting every estimate as certain."),
    ("history", "Historical inquiry combines documents with context and interpretation. A letter, receipt, or photograph can reveal everyday life, but each source also has an author, audience, and purpose. Comparing multiple accounts helps historians identify agreements, contradictions, and perspectives that a single narrative would conceal."),
    ("software", "Reliable software requires more than passing a demonstration. Teams write focused tests, review changes, monitor production behavior, and document operational decisions. Small interfaces and explicit error handling make failures easier to diagnose. Performance work should begin with measurements so that optimization addresses a demonstrated bottleneck rather than a guess."),
    ("ecology", "Ecologists study relationships among organisms and their environments across many scales. Field observations, sensors, and satellite images provide complementary evidence about changing habitats. Long term monitoring is especially valuable because short fluctuations can be mistaken for lasting trends. Conservation decisions should acknowledge uncertainty and local knowledge."),
    ("education", "Effective education gives learners opportunities to practice, receive feedback, and explain their reasoning. A clear task helps students connect new ideas with prior knowledge. Teachers can use short assessments to identify misconceptions and adjust instruction. Motivation grows when learners see meaningful progress and understand why the material matters."),
    ("cooking", "A practical recipe explains ingredients, quantities, timing, and sensory cues. Experienced cooks watch color, texture, and aroma instead of relying only on a clock. Preparing components in advance reduces confusion during busy preparation. Notes about substitutions and equipment help other cooks adapt the method to their own kitchen."),
]
for slug, text in topics:
    records.append({"id": slug, "source": "demo", "url": f"https://example.test/{slug}", "text": text})
(ROOT / "raw.jsonl").write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
print(f"Wrote {len(records)} records to {ROOT / 'raw.jsonl'}")
