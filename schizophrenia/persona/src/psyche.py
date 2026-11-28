"""PSYCHE 원본 구조: MFC 스키마, PatientHub 프롬프트(psyche/*.yaml), MFC 생성, 원본 환자 지시문.

MFC는 PatientHub PsycheGenerator와 같은 순서(Profile, History, Behavior)로 만든다.
"""
import json
import os
from typing import Literal

import yaml
from jinja2 import Template
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE_NOTE = '\n\nAdditional case information (the MFC must be consistent with it and must not contradict it):\n'


# PatientHub patienthub/schemas/psyche.py와 같은 필드. 구조화 출력이 기본값을 받지 않아 Description만 필수로 바꿈
class IdentifyingData(BaseModel):
    age: str = Field(alias='Age')
    sex: str = Field(alias='Sex')
    marital_status: Literal['Single', 'Married', 'Divorced', 'Widowed'] = Field(alias='Marital status')
    occupation: str = Field(alias='Occupation')


class Symptom(BaseModel):
    name: str = Field(alias='Name')
    length: str = Field(alias='Length')
    alleviating_factor: str = Field(alias='Alleviating factor')
    exacerbating_factor: str = Field(alias='Exacerbating factor')
    triggering_factor: str = Field(alias='Triggering factor')
    stressor: Literal['work', 'home', 'school', 'legal issue', 'medical comorbidity', 'interpersonal difficulty', 'none'] = Field(alias='Stressor')


class PresentIllness(BaseModel):
    symptom: Symptom = Field(alias='Symptom')


class PastPsychiatric(BaseModel):
    presence: str = Field(alias='Presence')
    description: str | None = Field(alias='Description')


class PastMedical(BaseModel):
    presence: str = Field(alias='Presence')
    history: str = Field(alias='History')


class Medication(BaseModel):
    medication_name: str = Field(alias='Medication name')
    duration: str = Field(alias='Duration')
    compliance: str = Field(alias='Compliance')
    effect: str = Field(alias='Effect')
    side_effect: str = Field(alias='Side effect')


class Family(BaseModel):
    diagnosis: str = Field(alias='Diagnosis')
    substance_use: str = Field(alias='Substance use')


class Childhood(BaseModel):
    home_environment: str = Field(alias='Home environment')
    members_of_family: str = Field(alias='Members of family')
    social_environment: str = Field(alias='Social environment')


class Social(BaseModel):
    childhood_history: Childhood = Field(alias='Childhood history')
    school_history: str = Field(alias='School history')
    work_history: str = Field(alias='Work history')


class Impulsivity(BaseModel):
    suicidal_ideation: Literal['High', 'Moderate', 'Low'] = Field(alias='Suicidal ideation')
    suicidal_plan: Literal['Presence', 'Absence'] = Field(alias='Suicidal plan')
    suicidal_attempt: Literal['Presence', 'Absence'] = Field(alias='Suicidal attempt')
    self_mutilating: Literal['High', 'Moderate', 'Low'] = Field(alias='Self-mutilating behavior risk')
    homicide_risk: Literal['High', 'Moderate', 'Low'] = Field(alias='Homicide risk')


class MFCProfile(BaseModel):
    identifying_data: IdentifyingData = Field(alias='Identifying data')
    chief_complaint: str = Field(alias='Chief complaint')
    present_illness: PresentIllness = Field(alias='Present illness')
    past_psychiatric_history: PastPsychiatric = Field(alias='Past psychiatric history')
    past_medical_history: PastMedical = Field(alias='Past medical history')
    current_medication: Medication = Field(alias='Current medication')
    family_history: Family = Field(alias='Family history')
    developmental_social_history: Social = Field(alias='Developmental/social history')
    impulsivity: Impulsivity = Field(alias='Impulsivity')


class MFCBehavior(BaseModel):
    general: str = Field(alias='General appearance/attitude/behavior')
    mood: str = Field(alias='Mood')
    affect: str = Field(alias='Affect')
    spontaneity: str = Field(alias='Spontaneity')
    verbal_productivity: Literal['Decreased', 'Normal', 'Increased'] = Field(alias='Verbal productivity')
    tone_of_voice: str = Field(alias='Tone of voice')
    social_judgement: str = Field(alias='Social judgement')
    insight: str = Field(alias='Insight')
    reliability: str = Field(alias='Reliability')
    perception: str = Field(alias='Perception')
    thought_process: str = Field(alias='Thought process')
    thought_content: str = Field(alias='Thought content')


def prompts(name):
    d = yaml.safe_load(open(os.path.join(ROOT, 'psyche', f'{name}.yaml'), encoding='utf-8'))['en']
    return {k: Template(v) for k, v in d.items()}


def make_mfc(chat, age, sex, diagnosis='Schizophrenia', case=None):
    """chat(messages, schema=None) -> 답. case: 팀 환자 프로필 같은 사례 설명. 있으면 세 단계 프롬프트 끝에 붙여
    MFC가 이를 따르게 한다(원본 프롬프트는 그대로)."""
    g, seed = prompts('generator'), dict(diagnosis=diagnosis, age=age, sex=sex)
    add = '' if not case else CASE_NOTE + case
    sysm = lambda s: [{'role': 'system', 'content': s}]
    profile = chat(sysm(g['MFC_Profile'].render(**seed) + add), MFCProfile)
    pj = json.dumps(profile, ensure_ascii=False)
    history = chat(sysm(g['MFC_History'].render(**seed, mfc_profile_json=pj) + add))
    behavior = chat(sysm(g['MFC_Behavior'].render(**seed, mfc_profile_json=pj, mfc_history_json=history) + add), MFCBehavior)
    return {'MFC-Profile': profile, 'MFC-History': history, 'MFC-Behavior': behavior}


def patient_prompt(mfc):
    """PSYCHE 원본 환자 지시문(PatientHub client.yaml)에 MFC를 넣는다."""
    return prompts('client')['system_prompt'].render(data={'mfc': json.dumps(mfc, ensure_ascii=False, indent=2)})
