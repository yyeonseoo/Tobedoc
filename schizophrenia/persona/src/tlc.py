"""TLC 정의와 단계 문구, 답변 단위 채점표, OpenAI 클라이언트와 비용 상한."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = os.path.join(ROOT, '..', '..', '.env')

LEVEL = {1: 'mild: it happens occasionally, and the answer is still mostly understandable',
         2: 'moderate: it happens frequently, and understanding is clearly impaired',
         3: 'severe: it dominates most of the answer, and it is hard to follow'}
DEF = {
    'DER': 'derailment: ideas slip off track onto obliquely related or unrelated ideas within the answer',
    'TAN': 'tangentiality: the reply is oblique or irrelevant to the question, not addressing it from the start or soon leaving it',
    'INC': 'incoherence (word salad): words and phrases are joined without meaningful grammatical or semantic connection within sentences',
    'PER': 'perseveration: persistent repetition of the same words, phrases or ideas',
    'CLANG': 'clanging: word choice is driven by sound (rhyme, alliteration) rather than meaning',
    'POV': ('poverty of speech: restriction in the amount of spontaneous speech, so replies are brief, '
            'unelaborated and add nothing beyond what is strictly asked'),
}


def symptom_lines(profile):
    """{'DER': 2} -> 지시문에 넣을 정의와 단계 줄."""
    return [f'- {DEF[t]}. Severity {lv} ({LEVEL[lv]}).' for t, lv in profile.items()]


ITEMS = ['derailment', 'tangentiality', 'incoherence', 'perseveration', 'clanging', 'circumstantiality', 'poverty_of_speech']
# 05까지 쓴 답변 단위 0~3점 변형 척도(원본 TLC는 면담 단위, reports/tlc_original.md)
RUBRIC = """You are an experienced psychiatrist rating formal thought disorder in a transcribed interview answer, using the definitions of Andreasen's Scale for the Assessment of Thought, Language and Communication (TLC). Rate only what is in the text. Most answers from ordinary people score 0.

Items:
- derailment: ideas slip off track onto obliquely related or unrelated ideas within the answer.
- tangentiality: the reply to the question is oblique or irrelevant; it does not address the question from the start or soon leaves it.
- incoherence: speech is incomprehensible at the level of the sentence; words or phrases are joined without meaningful grammatical or semantic connection (word salad).
- perseveration: persistent repetition of the same words, phrases or ideas.
- clanging: word choice is driven by sound (rhyme, alliteration) rather than meaning.
- poverty_of_speech: restriction in the amount of spontaneous speech; replies are brief and unelaborated.
- circumstantiality: indirect, delayed reaching of the goal because of excessive, tedious detail, but the goal IS eventually reached.

Scale for each item: 0 = absent, 1 = mild (occasional, speech still mostly understandable), 2 = moderate (frequent, understanding is impaired), 3 = severe (most of the answer, hard to follow).
Also give overall_disorganization (0-3): how disorganized the speech is overall as evidence of formal thought disorder. Circumstantiality alone or normal topic changes should not raise this much.

Return JSON only: {"derailment":n,"tangentiality":n,"incoherence":n,"perseveration":n,"clanging":n,"circumstantiality":n,"poverty_of_speech":n,"overall_disorganization":n}"""

# 원본 TLC(Andreasen 1986) 면담 단위 채점. 기준 문구: reports/tlc_original.md. 앞으로 TLC 채점은 이것으로 한다
ORIG_RANGE = {'derailment': 4, 'tangentiality': 4, 'incoherence': 4, 'clanging': 4, 'poverty_of_speech': 4,
              'circumstantiality': 3, 'perseveration': 3}
ORIG_RUBRIC = """You are an experienced psychiatrist rating formal thought disorder with Andreasen's Scale for the Assessment of Thought, Language and Communication (TLC, 1986). You will read one whole transcribed interview. Rate the whole interview once per item, as the original scale does. Rate only what is in the text. Delusional or hallucinatory content by itself is not formal thought disorder.

Items and original anchors:
- derailment: a pattern of spontaneous speech in which ideas slip off the track onto another that is clearly but obliquely related, or onto one that is completely unrelated. Count occurrences in the interview: 0 none, 1 once, 2 two to four times, 3 five to ten times, 4 more than ten times or the interview is incomprehensible.
- tangentiality: replying to a question in an oblique, tangential or irrelevant manner, from the start of the reply. Same counting anchors as derailment.
- incoherence: speech that is essentially incomprehensible at the level of the sentence (word salad). Same counting anchors.
- clanging: word choice governed by sound (rhyme, pun) rather than meaning. Same counting anchors.
- poverty_of_speech: restriction in the amount of spontaneous speech. 0 none, 1 occasional replies do not elaborate where elaboration would be expected, 2 some replies do not elaborate and many are monosyllabic or very brief, 3 replies rarely more than a few words and some questions go unanswered, 4 the patient says almost nothing. A short answer to a question that only asks for a short answer is not poverty.
- circumstantiality: indirect, delayed reaching of the goal through excessive tedious detail, but the goal is eventually reached. 0 none, 1 occasional, 2 several times, 3 frequent.
- perseveration: persistent repetition of words, ideas or subjects. 0 none, 1 one perseverated word or idea, 2 two or three, 3 four or more.

For each item give the score, and as evidence the answer numbers where it occurs (for counting items, one entry per occurrence). Return JSON only:
{"derailment":{"score":n,"turns":[k,...]}, "tangentiality":{...}, "incoherence":{...}, "clanging":{...}, "poverty_of_speech":{...}, "circumstantiality":{...}, "perseveration":{...}}"""


def interview_text(turns):
    return '\n\n'.join(f"Answer {k + 1}\nQ: {t['question']}\nA: {t['text']}" for k, t in enumerate(turns))


BUDGET = 2.5  # 달러, 기본 상한
PRICE_IN, PRICE_OUT = 2 / 1e6, 8 / 1e6  # GPT-4.1 기준(그보다 싼 모델이면 비용을 넉넉히 잡는 셈)


def client():
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ENV)
    return OpenAI()


class Budget:
    """토큰 사용량으로 비용을 누적해 파일에 적고, 상한을 넘으면 멈춘다."""
    def __init__(self, path, cap=BUDGET):
        self.path, self.cap = path, cap
        self.spent = json.load(open(path))['spent'] if os.path.exists(path) else 0.0

    def add(self, usage):
        self.spent += usage.prompt_tokens * PRICE_IN + usage.completion_tokens * PRICE_OUT
        json.dump({'spent': self.spent}, open(self.path, 'w'))
        if self.spent > self.cap:
            sys.exit(f'비용 상한 {self.cap}달러 도달 ({self.spent:.2f}). 중단.')
