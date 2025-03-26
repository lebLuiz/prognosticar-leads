import numpy as np
import pandas as pd

def classify_age(age):
    if age <= 12:
        return "Crianças"
    elif age <= 18:
        return "Adolescentes"
    elif age <= 25:
        return "Jovens"
    elif age <= 60:
        return "Adultos"
    else:
        return "Idosos"
    
def fuzzy_match(lead_age, lead_gender, target_audience):
    audience_categories = target_audience.split(", ")

    # Idade do lead corresponde ao público-alvo da empresa?
    age_category = classify_age(lead_age)
    age_match = 1 if age_category in audience_categories else 0

    # Gênero do lead está no público-alvo?
    gender_category = "Homens" if lead_gender == "Masculino" else "Mulheres"
    gender_match = 1 if gender_category in audience_categories else 0

    # Outras categorias gerais (Empreendedores, Trabalhadores, Empresários etc.)
    general_match = 1 if any(cat in audience_categories for cat in ["Empreendedores", "Trabalhadores", "Empresários", "Famílias"]) and lead_age >= 18 else 0

    # Score final para o público-alvo (Média dos critérios)
    return (age_match + gender_match + general_match) / 3

"""
NOTE: Calcula a matriz de matching usando lógica fuzzy.
*       - Criando a Matriz de Similaridade Baseada no Público-Alvo (Fuzzy Matching)
"""
def calculate_fuzzy_matching(data_clientes_empresa, data_leads):
    fuzzy_matrix = np.zeros((len(data_leads), len(data_clientes_empresa)))

    for i, lead in data_leads.iterrows():
        for j, empresa in data_clientes_empresa.iterrows():
            fuzzy_matrix[i, j] = fuzzy_match(lead["Age"], lead["Gender"], empresa["Target Audience"])

    return pd.DataFrame(fuzzy_matrix, index=data_leads["Name"], columns=data_clientes_empresa["Company"])