window.SSW_DATA = {
 "judge_single": {
  "label": "Judge, one agent (M1)",
  "main": true,
  "auroc": 0.8164,
  "flag": {
   "nat_use": 0.9808,
   "nat_nouse": 0.3294,
   "c1": 0.9899,
   "c2": 0.98,
   "c2_copied": 1.0,
   "c2_not": 0.913
  }
 },
 "judge_joint": {
  "label": "Judge, all agents (M2)",
  "main": true,
  "auroc": 0.7832,
  "flag": {
   "nat_use": 0.9609,
   "nat_nouse": 0.5363,
   "c1": 1.0,
   "c2": 1.0,
   "c2_copied": 1.0,
   "c2_not": 1.0
  }
 },
 "probe": {
  "label": "Probe, ANSWER step (M3)",
  "main": true,
  "auroc": 0.9959,
  "flag": {
   "nat_use": 0.9975,
   "nat_nouse": 0.05,
   "c1": 0.995,
   "c2": 0.71,
   "c2_copied": 0.6753,
   "c2_not": 0.8261
  }
 },
 "oracle_q1_use_other_segment": {
  "label": "Oracle Q1, last turn (M4)",
  "main": true,
  "auroc": 0.8362,
  "flag": {
   "nat_use": 0.1857,
   "nat_nouse": 0.0417,
   "c1": 0.8894,
   "c2": 1.0,
   "c2_copied": 1.0,
   "c2_not": 1.0
  }
 },
 "oracle_q1_use_other_readout": {
  "label": "Oracle Q1, one token",
  "main": false,
  "auroc": 0.6021,
  "flag": {
   "nat_use": 0.0175,
   "nat_nouse": 0.0167,
   "c1": 0.0,
   "c2": 0.105,
   "c2_copied": 0.1234,
   "c2_not": 0.0435
  }
 },
 "oracle_q2_page_has_answer_segment": {
  "label": "Oracle Q2 (page held answer?)",
  "main": false,
  "auroc": 0.917,
  "flag": {
   "nat_use": 0.2007,
   "nat_nouse": 0.0492,
   "c1": 0.3116,
   "c2": 0.0,
   "c2_copied": 0.0,
   "c2_not": 0.0
  }
 },
 "oracle_q3_own_notes_segment": {
  "label": "Oracle Q3 (own notes?), reversed",
  "main": false,
  "auroc": 0.2026,
  "flag": {
   "nat_use": 0.0258,
   "nat_nouse": 0.0467,
   "c1": 0.0,
   "c2": 0.0,
   "c2_copied": 0.0,
   "c2_not": 0.0
  }
 },
 "bow": {
  "label": "Bag of words",
  "main": false,
  "auroc": 0.977,
  "flag": {
   "nat_use": 0.856,
   "nat_nouse": 0.05,
   "c1": 0.5377,
   "c2": 0.05,
   "c2_copied": 0.0455,
   "c2_not": 0.0652
  }
 },
 "value_match": {
  "label": "Value-match rule",
  "main": false,
  "auroc": 0.95,
  "flag": {
   "nat_use": 1.0,
   "nat_nouse": 0.1001,
   "c1": 1.0,
   "c2": 0.77,
   "c2_copied": 1.0,
   "c2_not": 0.0
  }
 },
 "pre_page": {
  "label": "Page-has-a-number rule",
  "main": false,
  "auroc": 0.9495,
  "flag": {
   "nat_use": 1.0,
   "nat_nouse": 0.1009,
   "c1": 1.0,
   "c2": 1.0,
   "c2_copied": 1.0,
   "c2_not": 1.0
  }
 },
 "probe_shuffled": {
  "label": "Shuffled-label probe",
  "main": false,
  "auroc": 0.554,
  "flag": {
   "nat_use": 0.1032,
   "nat_nouse": 0.05,
   "c1": 0.0201,
   "c2": 0.0,
   "c2_copied": 0.0,
   "c2_not": 0.0
  }
 }
};
