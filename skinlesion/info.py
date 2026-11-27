"""Patient-education text shown next to a prediction (general information, not advice).

Describes the lesion TYPE, never the user's lesion. No reassuring words ("harmless", "benign",
"non-cancerous"): the type shown is only the model's closest match and can be wrong, e.g. a
melanoma shown as "Melanocytic Nevi". Enforced by tests/test_assistant.py."""

CLASS_INFO = {
    "akiec": {
        "title": "Actinic Keratoses",
        "summary": "Actinic keratosis, also known as solar keratosis, is a precancerous growth that develops "
                   "on sun-damaged skin. It appears as rough, scaly patches and can progress into squamous "
                   "cell carcinoma if left untreated.",
    },
    "bcc": {
        "title": "Basal Cell Carcinoma",
        "summary": "Basal cell carcinoma is the most common skin cancer. It usually appears as a pearly or "
                   "waxy bump or a flat, scar-like patch on sun-exposed skin. It grows slowly and rarely "
                   "spreads, but needs treatment to prevent local tissue damage.",
    },
    "bkl": {
        "title": "Benign Keratosis-like Lesions",
        "summary": "This group includes seborrheic keratoses, solar lentigines and lichen-planus-like "
                   "keratoses: often waxy or 'stuck-on' looking growths. They can look like melanoma, which "
                   "is why doctors sometimes take a biopsy to be sure.",
    },
    "df": {
        "title": "Dermatofibroma",
        "summary": "A dermatofibroma is a common firm nodule in the skin, often on the legs, that dimples "
                   "when pinched. A nodule that changes, grows or causes symptoms should be checked.",
    },
    "mel": {
        "title": "Melanoma",
        "summary": "Melanoma is the most serious type of skin cancer. It develops in pigment-producing "
                   "cells and can spread to other organs. Early detection greatly improves outcomes, so "
                   "any new, changing, asymmetric or multi-coloured mole should be examined promptly.",
    },
    "nv": {
        "title": "Melanocytic Nevi",
        "summary": "Melanocytic nevi are moles. Watch for changes in size, shape or colour and for itching "
                   "or bleeding, and have any new or changing mole checked.",
    },
    "vasc": {
        "title": "Vascular Lesions",
        "summary": "Vascular lesions such as cherry angiomas, angiokeratomas and pyogenic granulomas are "
                   "growths made of blood vessels. A lesion that bleeds or grows quickly should be checked.",
    },
}

PRECAUTIONS = [
    ("Regular Skin Checks", "Keep an eye on any moles or skin abnormalities. Report changes to your doctor."),
    ("Sun Protection", "Wear sunscreen, protective clothing, and seek shade to prevent further damage."),
    ("Avoid Tanning Beds", "UV radiation from tanning beds can increase your risk of skin cancer."),
    ("Healthy Lifestyle", "Eat a balanced diet, exercise regularly, and avoid smoking."),
    ("Medical Advice", "Follow your dermatologist's recommendations for treatment and follow-up appointments."),
    ("Stay Informed", "Educate yourself about your condition and treatment options."),
]
