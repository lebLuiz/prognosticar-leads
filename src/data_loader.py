import pandas as pd

"""
NOTE: Carrega os datasets de clientes e leads.
"""

def load_data():
    data_clientes_empresa = pd.read_csv('data/DataSetCustomers.csv', sep=';')
    data_leads = pd.read_csv('data/DataSetLeads.csv', sep=';')
    return data_clientes_empresa, data_leads