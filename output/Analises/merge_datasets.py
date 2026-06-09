import os
from datetime import datetime

import pandas as pd
from tqdm import tqdm

# Colunas padrão do CSV
standard_columns = [
    "DEPUR 2",  # "ORG", "CODV2", "REGION", "ZONA",
    "MATERIAL",  # "DEPARA PTV", "FAMILIA", "DEPARA RF",
]

files_dict = {
    "RF1": {
        "path": "../data/Historico Prevision de Ventas/2022/Copia de PTV SOP ENE - MAY 2022 RF1.xlsx",
        "sheet_name": "BASE RF1",
        "columns": ["01/01/2022"],  # "2022-01-01 00:00:00"
    },
    "RF2": {
        "path": "../data/Historico Prevision de Ventas/2022/PTV SOP FEB - DIC 2022 RF2.xlsx",
        "sheet_name": "BASE RF2",
        "columns": ["01/02/2022"],
    },
    "RF3": {
        "path": "../data/Historico Prevision de Ventas/2022/PTV SOP MAR - DIC 2022 RF3.xlsx",
        "sheet_name": "BASE RF3",
        "columns": ["01/03/2022"],
    },
    "RF4": {
        "path": "../data/Historico Prevision de Ventas/2022/PTV SOP ABR - DIC 2022 RF4 -Restricto.xlsx",
        "sheet_name": "BASE RF4",
        "columns": ["01/04/2022"],
    },
    "RF5": {
        "path": "../data/Historico Prevision de Ventas/2022/PTV SOP MAY - DIC 2022 RF5 -Restricto V2.xlsx",
        "sheet_name": "BASE RF5",
        "columns": ["01/05/2022"],
    },
    "RF6": {
        "path": "../data/Historico Prevision de Ventas/2022/PTV SOP JUNIO - DIC 2022 RF6 - Restricto.xlsx",
        "sheet_name": "BASE RF6",
        "columns": [
            "01/06/2022",
            "01/07/2022",
            "01/08/2022",
            "01/09/2022",
            "01/10/2022",
            "01/11/2022",
            "01/12/2022",
        ],
    },
    # "RF6": {
    #     "path": "../data/Historico Prevision de Ventas/2022/PTV SOP JUNIO - DIC 2022 RF6 - Restricto.xlsx",
    #     "sheet_name": "BASE RF6",
    #     "columns": [
    #         "01/06/2022", "01/07/2022", "01/08/2022", "01/09/2022",
    #         "01/10/2022", "01/11/2022", "01/12/2022",
    #     ],
    # },
}


def format_date(date):
    try:
        y, m, d = date.split()[0].split("-")
        return f"{d}/{m}/{y}"

    except Exception as e:
        print(e)
        return date


def merge_excel_data(df_csv, excel_path, sheet_name, columns):

    df_excel = pd.read_excel(excel_path, sheet_name=sheet_name)

    df_excel.columns = df_excel.columns.astype(str)
    df_excel.columns = [
        format_date(col) if "-" in col else col for col in df_excel.columns
    ]

    df_excel = df_excel[standard_columns + columns]

    # Merge Excel data with CSV data
    df_csv = pd.merge(
        df_csv,
        df_excel,
        how="left",
        left_on=standard_columns,
        right_on=standard_columns,
    )

    return df_csv


if __name__ == "__main__":
    new_csv_path = "historical_merge.csv"

    if os.path.exists(new_csv_path):
        df_csv = pd.read_csv(new_csv_path)
    else:
        df_csv = pd.read_excel(
            files_dict["RF1"]["path"], sheet_name=files_dict["RF1"]["sheet_name"]
        )
        df_csv = df_csv[standard_columns]

    for key, value in tqdm(files_dict.items()):
        excel_path = value["path"]
        sheet_name = value["sheet_name"]
        columns = value["columns"]

        df_merged = merge_excel_data(df_csv, excel_path, sheet_name, columns)
        df_csv = df_merged.copy()
        df_merged.to_csv(new_csv_path, index=False)

        del df_merged


# df_excel.columns =df_excel.columns.map(lambda t: t.strftime("%d/%m/%Y"))
# df_excel.columns = df_excel.columns.map(lambda t: t.strftime("%d/%m/%Y") if isinstance(t, pd.Timestamp) else t)


# Convert date columns to datetime and then format them
# date_columns = [col for col in df_excel.columns if isinstance(col, pd.Timestamp)]
# for col in date_columns:
#     df_excel[col] = df_excel[col].dt.strftime("%d/%m/%Y")
