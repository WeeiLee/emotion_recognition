import pandas as pd
# se usa para experimentos de muestreo equilibrado por idioma
def sample_equal_by_language(df, languages, seed=42):
    groups = []

    for lang in languages:
        lang_df = df[df["language"] == lang].copy()
        if len(lang_df) == 0:
            raise ValueError(f"No samples for language {lang}")
        groups.append(lang_df)

    min_count = min(len(g) for g in groups)

    balanced = [
        g.sample(n=min_count, random_state=seed, replace=False)
        for g in groups
    ]

    return (
        pd.concat(balanced)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

# funcion auxiliar para agregar una columna id_persona al DataFrame
def add_actor_id(df):
    df = df.copy()
    df["actor_id"] = df["video_name"].str.extract(r"^(\d+)")
    return df

# excluir algunos casos no seguros de dataset de entrenamiento, personas que no sabe si son nativos
def filter_native(df):
    exclude_ids = {"201", "202", "203", "204", "206"}
    df = add_actor_id(df)

    return df[
        df["language"].isin(["IT", "SP"])
        & (~df["actor_id"].isin(exclude_ids))
    ].reset_index(drop=True)

def filter_en_matched_to_native(df, native_df):
    df = add_actor_id(df)
    native_actors = set(native_df["actor_id"].unique())

    return df[
        (df["language"] == "EN")
        & (df["actor_id"].isin(native_actors))
    ].reset_index(drop=True)