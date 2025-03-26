from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

"""
NOTE: Calcula a Similaridade de Cosseno entre os leads e as empresas.
* Aplicando TF-IDF e Cosine Similarity
"""
def calculate_similarity(data_clientes_empresa, data_leads):
    vectorizer = TfidfVectorizer()
    clientes_matrix = vectorizer.fit_transform(data_clientes_empresa["Features"])
    leads_matrix = vectorizer.transform(data_leads["Features"])

    similarity_matrix = cosine_similarity(leads_matrix, clientes_matrix)

    return pd.DataFrame(similarity_matrix, index=data_leads["Name"], columns=data_clientes_empresa["Company"])