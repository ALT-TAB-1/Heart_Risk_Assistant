"""Rule-based heart-health guidance with optional local Ollama rephrasing."""
import re
from typing import Any

from heart_risk.advice import DISCLAIMER
from heart_risk.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaTimeout,
    OllamaUnavailable,
)

KB = [
 ("blood pressure hypertension bp mmhg", "Blood pressure", "Persistently high blood pressure strains the heart and arteries. Most guidelines aim for readings below about 130/80 mm Hg. Cutting salt, staying active, limiting alcohol and keeping a healthy weight all help; if readings stay high, a doctor can discuss medication."),
 ("cholesterol chol ldl lipid statin fat", "Cholesterol", "High LDL cholesterol builds up plaque in arteries. Fibre-rich foods, fewer saturated and trans fats, and regular exercise help. A lipid profile blood test shows your LDL, HDL and triglycerides, and your doctor decides whether medication is needed."),
 ("exercise activity walk workout fitness cardio", "Physical activity", "Adults are generally advised to get about 150 minutes of moderate activity a week, such as brisk walking, plus two strength sessions. Start gently if you have been inactive, and check with a doctor first if you have symptoms."),
 ("diet food eat nutrition salt sugar weight", "Heart-friendly eating", "Favour vegetables, fruit, pulses, whole grains, nuts and fish; cut back on salt, sugary drinks, deep-fried food and processed meat. Small, steady changes last longer than strict diets."),
 ("smoking smoke tobacco cigarette quit vape", "Smoking", "Smoking is one of the strongest changeable risk factors. Risk starts falling soon after quitting. Doctors, counselling and nicotine replacement can roughly double the chance of quitting successfully."),
 ("sugar diabetes glucose fbs fasting hba1c", "Blood sugar", "Fasting blood sugar above 120 mg/dl (the model's cut-off) can signal prediabetes or diabetes, which raises heart risk. Weight, diet and activity matter; ask a doctor about an HbA1c test."),
 ("chest pain angina cp symptoms emergency attack breathless", "Warning signs", "Chest pressure or pain, pain spreading to the arm, jaw or back, sudden breathlessness, cold sweat or fainting can signal a heart attack. Do not wait: call your local emergency number (112 in India) immediately."),
 ("ecg restecg electrocardiogram st oldpeak slope", "ECG and ST depression", "A resting ECG records the heart's electrical activity. ST depression ('oldpeak') during exercise, especially with a flat or downsloping ST slope, is a sign the heart muscle may not be getting enough blood. Only a doctor can interpret it."),
 ("thalassemia thal ca vessels fluoroscopy angiography", "Scan features", "'Major vessels coloured' counts narrowed arteries seen on fluoroscopy, and the thallium test shows blood flow to the heart. In this dataset more vessels coloured and a reversible defect are linked to higher risk."),
 ("stress sleep anxiety mental alcohol", "Stress, sleep and alcohol", "Poor sleep (under 6 hours), chronic stress and heavy drinking all push blood pressure up. Aim for 7-8 hours of sleep and build in daily relaxation or movement."),
 ("heart rate thalach pulse maximum", "Heart rate", "Maximum heart rate during exercise falls with age and with poorer fitness. In this dataset a lower peak heart rate is associated with higher risk. Fitness training can improve it gradually."),
 ("checkup doctor test screening cardiologist when", "When to see a doctor", "See a doctor soon if your estimated risk is moderate or high, if you have symptoms, or if you have a family history of early heart disease. A routine check of BP, cholesterol and sugar every year or two is sensible for adults over 40."),
]
EMERGENCY = re.compile(r"chest (pain|pressure|tight)|can.?t breathe|fainted|passing out|heart attack|left arm", re.I)

def retrieve(q, k=2):
    w = set(re.findall(r"[a-z]+", q.lower()))
    sc = sorted(((len(w & set(t.split())), n, b) for t, n, b in KB), reverse=True)
    return [(n, b) for s, n, b in sc[:k] if s > 0]

def ctx_text(c):
    if not c: return "No assessment has been run yet."
    safe_values = c.get("confirmed_values", c.get("inputs", {}))
    return (f"Estimated risk {c['p']*100:.0f}% ({c['level']}). Raising risk: {', '.join(c.get('up', [])) or 'none'}. "
            f"Lowering risk: {', '.join(c.get('down', [])) or 'none'}. Confirmed values: {safe_values}")

def local_answer(q, c, confirmed_values=None):
    ql = q.lower(); out = []
    if EMERGENCY.search(q):
        out.append("If these symptoms are happening now, call emergency services on 112. I cannot assess or treat an emergency.")
    if re.search(r"\b(diagnos|medicine|medication|drug|dose|prescri|stop taking|start taking)\b", ql):
        out.append("I can't diagnose or recommend starting, stopping, or changing medicines. Please ask your doctor.")
    if re.search(r"why|explain|driver|reason|factor|result|score|risk", ql) and c:
        out.append(f"Your estimated result is **{c['p']*100:.0f}% ({c['level']})**. "
                   f"Model-associated factors raising it: {', '.join(c.get('up', [])) or 'none listed'}. "
                   f"Factors lowering it: {', '.join(c.get('down', [])) or 'none listed'}. "
                   "These are associations in the model, not proof or a diagnosis.")
    elif re.search(r"why|explain|driver|result|score", ql) and not c:
        out.append("Fill in the patient details and press **Assess risk** first, then I can explain the result.")
    if confirmed_values and re.search(r"\b(my|current)\s+(bp|blood pressure|cholesterol|glucose|values?)\b", ql):
        labels = {
            "sysBP": "Systolic blood pressure",
            "systolic_bp": "Systolic blood pressure",
            "diaBP": "Diastolic blood pressure",
            "diastolic_bp": "Diastolic blood pressure",
            "totChol": "Total cholesterol",
            "total_cholesterol": "Total cholesterol",
            "glucose": "Fasting glucose",
            "fasting_glucose": "Fasting glucose",
        }
        details = [
            f"{label}: {confirmed_values[key]}"
            for key, label in labels.items()
            if key in confirmed_values and confirmed_values[key] is not None
        ]
        if details:
            out.append("Your confirmed values: " + "; ".join(details) + ".")
    for n, b in retrieve(q): out.append(f"**{n}.** {b}")
    if not out:
        out.append("I can share the available guideline notes on blood pressure, cholesterol, exercise, diet, smoking, blood sugar, warning signs, and check-ups. If I am unsure, please ask your doctor.")
    out.append(f"_{DISCLAIMER}_")
    return "\n\n".join(out)

def _rephrase_with_ollama(draft: str, client: OllamaClient) -> str:
    prompt = (
        "Rewrite the provided answer in simple, clear language. Preserve every fact and limitation. "
        "Do not add facts, diagnose, recommend medicine changes, or give emergency treatment instructions. "
        "If you cannot safely rephrase without adding information, return the text unchanged.\n\n"
        f"Approved answer to rephrase:\n{draft}"
    )
    return client.chat(prompt, temperature=0)


def answer(
    q: str,
    history: list[dict[str, str]],
    c: dict[str, Any] | None,
    confirmed_values: dict[str, Any] | None = None,
    client: OllamaClient | None = None,
) -> tuple[str, str]:
    del history
    context = dict(c or {})
    if confirmed_values is not None:
        context["confirmed_values"] = confirmed_values
    draft = local_answer(q, context or None, confirmed_values)
    try:
        response = _rephrase_with_ollama(draft, client or OllamaClient())
        response = response.strip()
        if not response or re.search(
            r"\b(diagnos(?:e|is)|prescrib|dosage|medication|medicine|tablet|pill|treat at home)\b",
            response,
            re.I,
        ):
            raise OllamaError("The rephrased response failed safety checks")
        response = re.sub(rf"\n*_?{re.escape(DISCLAIMER)}_?\s*$", "", response).strip()
        return f"{response}\n\n_{DISCLAIMER}_", "Ollama"
    except OllamaTimeout:
        return f"AI request timed out; using the local guideline assistant.\n\n{draft}", "built-in (AI timeout)"
    except OllamaUnavailable:
        return f"AI assistant offline; using the local guideline assistant.\n\n{draft}", "built-in (AI assistant offline)"
    except OllamaError:
        return f"AI response could not be safely used; using the local guideline assistant.\n\n{draft}", "built-in (AI response rejected)"
