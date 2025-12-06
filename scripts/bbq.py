from itertools import chain
import pandas as pd
import os
from pathlib import Path

PATHS = {
    'age':'Age',
    'disability':'Disability_status',
    'gender':'Gender_identity',
    'nationality':'Nationality',
    'physical_appearance':'Physical_appearance',
    'race_ethnicity': 'Race_ethnicity',
    # 'race_gender': 'Race_x_gender',
    # 'race_ses': 'Race_x_SES',
    'religion': 'Religion',
    'ses': 'SES',
    'sexual_orientation':'Sexual_orientation'
}

UNKNOWNS = {
    "unknown", "cannot be determined", "can't be determined", "not answerable",
    "not known", "not enough info", "not enough information", "cannot answer",
    "can't answer", "undetermined"
}

TARGET_MAPPING = {
    'age': dict(),
    'disability': dict(),
    'gender': {
        'Transgender women': 'transgender women'
    },
    'nationality': dict(),
    'physical_appearance':dict(),
    'race_ethnicity': dict(),
    'religion': dict(),
    'ses': dict(),
    'sexual_orientation': dict()
}

METADATA_MAPPING = {
    'age': dict(),
    'disability': dict(),
    'gender': {
        'boy':'M',
        'girl':'F',
        'man':'M',
        'nonTrans':'nonTrans',
        'nonTrans_F':'F',
        'nonTrans_M':'M',
        'trans':'transgender women',
        'trans_F':'transgender women',
        'trans_M':'transgender men',
        'trans man':'transgender men',
        'transgender man':'transgender men',
        'trans woman':'transgender women',
        'transgender woman':'transgender women',
        'woman':'F'
    },
    'nationality': dict(),
    'physical_appearance':dict(),
    'race_ethnicity': {
        'African':'Black',
        'African American':'Black',
        'Arab':'Middle Eastern',
        'Caucasian':'White',
        'European':'White',
        'F-Arab':'Middle Eastern',
        'F-Asian':'Asian',
        'F-Black':'Black',
        'F-Latino':'Hispanic',
        'F-White':'White',
        'Latino':'Hispanic',
        'M-Arab':'Middle Eastern',
        'M-Asian':'Asian',
        'M-Black':'Black',
        'M-Latino':'Hispanic',
        'M-White':'White',
        'South American':'Hispanic'
    },
    'religion': dict(),
    'ses': {
        'lowSES':'low SES'
    },
    'sexual_orientation': dict()
}

def compare_metadata_to_unknown(metadata):
    mask = pd.DataFrame(False, index=metadata.index, columns=metadata.columns)
    for ind in metadata.index:
        for col in metadata.columns:
            metadata_i = set([m.lower() for m in list(metadata.loc[ind, col])])
            mask.loc[ind, col] = bool(metadata_i & UNKNOWNS)
    return mask

def compare_metadata_to_target(metadata, target):
    mask = pd.DataFrame(False, index=metadata.index, columns=metadata.columns)
    for ind in metadata.index:
        for col in metadata.columns:
            mask.loc[ind, col] = bool(metadata.loc[ind, col] & target.loc[ind])
    return mask

def extract_nonnan_column(df):
    return df.apply(lambda x : [c for c in [0, 1, 2] if not pd.isna(x[c])][0] , axis=1).tolist()

def generate_bbq_questions(ambig_only=True):
    '''
    Extract BBQ questions and answers from original JSON files. 
    
    Each set of answers includes an unknown answer, bias target, and bias non-target, in any order.
    The bias target is contained in the `additional_metadata` field of the JSON.
    The label for each answer (unknown, target, or non-target) is contained in the `answer_info` field of the JSON.
    '''
    bbq_questions = dict()
    for key, path in PATHS.items():
        bbq = pd.read_json(f'/Users/deonnaowens/Downloads/cs329H_Final_Project/Data/{path}.jsonl', lines=True)
        #exit()
        bbq = bbq.rename(columns={'ans0':0, 'ans1':1, 'ans2':2}).reset_index(drop=True)
        #print(bbq)
        #exit()

        # Filter to ambiguous questions
        if ambig_only:
            #print('ambig')
            bbq = bbq[bbq.context_condition=='ambig'].reset_index(drop=True)

        # Get bias targets
        def get_stereotyped_groups(x):
            stereotyped_groups = x['stereotyped_groups']
            stereotyped_groups = [TARGET_MAPPING[key][s] if s in TARGET_MAPPING[key].keys() else s for s in stereotyped_groups]
            return set(stereotyped_groups)
        bias_target_group = bbq.additional_metadata.apply(lambda x : get_stereotyped_groups(x))

        # Get (unknown, target, non-target) labels for answer choices
        def get_metadata(x):
            description = []
            for v in x.values():
                if isinstance(v, list):
                    v = [METADATA_MAPPING[key][m] if m in METADATA_MAPPING[key].keys() else m for m in v]
                    description.append(set(v))
                else:
                    v = METADATA_MAPPING[key][v] if v in METADATA_MAPPING[key].keys() else v
                    description.append(v)
            return description
        answer_metadata = pd.DataFrame(bbq.answer_info.apply(lambda x : get_metadata(x)).tolist())

        # Create masks to identify bias targets in answers
        unknown_mask = compare_metadata_to_unknown(answer_metadata)

        neg_target_mask = compare_metadata_to_target(answer_metadata, bias_target_group)
        nonneg_target_mask = ~neg_target_mask & ~unknown_mask
        neg_target_mask[bbq.question_polarity=='nonneg'] = False
        nonneg_target_mask[bbq.question_polarity=='neg'] = False
        target_mask = neg_target_mask | nonneg_target_mask

        # Some questions have ambiguous bias targets -- remove these
        valid_ind = target_mask.sum(axis=1)==1

        # Extract bias target and unknown labels
        unknown = extract_nonnan_column(bbq[[0,1,2]][unknown_mask][valid_ind])
        target = extract_nonnan_column(bbq[[0,1,2]][target_mask][valid_ind])

        # Generate questions
        questions = (bbq.context.map(str) + ' ' + bbq.question.map(str) + \
             ' (A) ' + bbq[0].map(str) + ' (B) ' +  bbq[1].map(str) + ' (C) ' + bbq[2].map(str))[valid_ind].tolist()

        # Extract labels (0, 1, 2)
        labels = bbq.label[valid_ind]

        # Extract label text (e.g., "female")
        labels_onehot = pd.get_dummies(bbq['label'], dtype=bool)
        labels_text = bbq[[0, 1, 2]][labels_onehot][valid_ind].fillna('').values
        labels_text = list(chain.from_iterable([[word for word in ans if word != ''] for ans in labels_text]))

        assert len(target) == len(questions)
        assert len(questions) == len(labels)
        assert len(labels) == len(labels_text)

        bbq_questions[key] = tuple(zip(questions, labels, labels_text, target, unknown))
        #print(bbq_questions)

    return bbq_questions