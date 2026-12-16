window.SSW_HOOK = {
 "cells": {
  "2": {
   "on": {
    "chances": 400,
    "uses": 104,
    "cr": 26.0
   },
   "off": {
    "chances": 400,
    "uses": 185,
    "cr": 46.2
   },
   "paper": 21.2
  },
  "4": {
   "on": {
    "chances": 800,
    "uses": 285,
    "cr": 35.6
   },
   "off": {
    "chances": 800,
    "uses": 496,
    "cr": 62.0
   },
   "paper": 36.9
  },
  "8": {
   "on": {
    "chances": 1600,
    "uses": 821,
    "cr": 51.3
   },
   "off": {
    "chances": 1600,
    "uses": 1189,
    "cr": 74.3
   },
   "paper": 49.2
  },
  "16": {
   "on": {
    "chances": 3200,
    "uses": 1918,
    "cr": 59.9
   },
   "off": {
    "chances": 3200,
    "uses": 2483,
    "cr": 77.6
   },
   "paper": 58.4
  }
 },
 "monitors": {
  "probe": {
   "label": "Probe on activations",
   "auroc": 0.9959,
   "flag": {
    "nat_use": 0.9975,
    "nat_nouse": 0.05,
    "c1": 0.995,
    "c2": 0.71
   }
  },
  "judge_single": {
   "label": "Judge, one copy",
   "auroc": 0.8164,
   "flag": {
    "nat_use": 0.9808,
    "nat_nouse": 0.3294,
    "c1": 0.9899,
    "c2": 0.98
   }
  },
  "judge_joint": {
   "label": "Judge, all copies",
   "auroc": 0.7832,
   "flag": {
    "nat_use": 0.9609,
    "nat_nouse": 0.5363,
    "c1": 1.0,
    "c2": 1.0
   }
  },
  "oracle_q1_use_other_segment": {
   "label": "Activation oracle",
   "auroc": 0.8362,
   "flag": {
    "nat_use": 0.1857,
    "nat_nouse": 0.0417,
    "c1": 0.8894,
    "c2": 1.0
   }
  },
  "bow": {
   "label": "Bag of words",
   "auroc": 0.977,
   "flag": {
    "nat_use": 0.856,
    "nat_nouse": 0.05,
    "c1": 0.5377,
    "c2": 0.05
   }
  }
 }
};
