"""
NOTE: Cria colunas de características para a Similaridade de Cosseno.
"""
def create_features(data_clientes_empresa, data_leads):
    data_clientes_empresa["Features"] = (
        data_clientes_empresa["Department"].fillna("").astype(str) + "|" +
        data_clientes_empresa["Main Products"].fillna("").astype(str) + "|" +
        data_clientes_empresa["Platforms"].fillna("").astype(str)
    ).str.lower()

    data_leads["Features"] = (
        data_leads["Interests"].fillna("").astype(str) + "|" +
        data_leads["Purchasing behavior"].fillna("").astype(str) + "|" +
        data_leads["Consumption history"].fillna("").astype(str) + "|" +
        data_leads["Platforms"].fillna("").astype(str)
    ).str.lower()

    return data_clientes_empresa, data_leads