
import pandas as p


# list of structural tectonic zones west to east
analysis_zones = ['MDHSZ', 'GS', 'CBSZ', 'CMZI (Grt)', 'CMZI (Crd)']



def save_labels(
        df, 
        output_path, 
        sample_cols=['sample', 'analysis_zone', 'lithology', 'mnz', 'domain_reclassified'], 
        age_cols=['age', 'error'],
        label_cols=['label'],
        additional_cols=None
        ):

    cols = sample_cols + (additional_cols or []) + age_cols + label_cols
    output = df[cols]
    output.to_csv(output_path, index=False)



def reorder_cluster_labels(df, label_col='label', age_col='age'):

    means = (
        df.loc[df[label_col] != -1]
        .groupby(label_col)[age_col]
        .mean()
        .sort_values()
    )

    mapper = {old: new for new, old in enumerate(means.index)}
    mapper[-1] = -1

    df[label_col] = df[label_col].map(mapper)

    return df
