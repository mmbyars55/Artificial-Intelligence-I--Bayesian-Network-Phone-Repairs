
"""
# ===============================================
#  Created by: Kenny Davila Castellanos
#              for CSC 380/480
#
#  MODIFIED BY: Matt Byars
# ===============================================
"""

import sys

from step1_build_BN_from_data import load_data
# The main Bayesian Network
from pgmpy.models import DiscreteBayesianNetwork
# The Conditional Probability Tables
from pgmpy.factors.discrete import TabularCPD
# Inference
from pgmpy.inference import VariableElimination
from typing import Dict


def compute_EU_no_action(infer: VariableElimination, evidence: Dict, sell_value: float):
    # TODO: implement computation of expected utility when NO action is taken
    #       This assumes that the sold will be sold "as-is".
    sale_prob= infer.query(variables=["SuccessfulSale"], evidence=evidence)

    return sale_prob.values[1]*sell_value


def compute_EU_cleaning(infer: VariableElimination, evidence: Dict, sell_value: float, action_cost):
    # TODO: implement computation of expected utility when Cleaning is performed
    #       This affects the IsDirty state which further changes the final Sale probability
    evidence_copy=evidence.copy()
    evidence_copy["IsDirty"]=0
    sale_prob= infer.query(variables=["SuccessfulSale"], evidence=evidence_copy)
    return (sale_prob.values[1]*sell_value)-action_cost


def compute_EU_std_service(infer: VariableElimination, evidence: Dict, sell_prices: Dict, action_cost):
    # TODO: implement computation of expected utility when Standard Service is performed
    #       The phone is cleaned and the battery is replaced with a working one
    #       This affects several downstream possibilities, ultimately changing the final Sale probability

    # We do not know if phone will be functional afterward, and what will be its final SellValueRange.
    # Use marginalization over functional, and consider all possible SellValueRange
    evidence_copy=evidence.copy()
    evidence_copy["IsDirty"]=0
    evidence_copy["WeakBattery"]=0
    evidence_copy.pop("Functional")
    evidence_copy.pop("SellValueRange")
    probability_table= infer.query(variables=["SellValueRange", "SuccessfulSale"], evidence=evidence_copy)
    LSprobability= probability_table.values[0][1]
    MSprobability= probability_table.values[1][1]
    HSprobability= probability_table.values[2][1]
    return (LSprobability*sell_prices["0"]+ MSprobability*sell_prices["1"]+HSprobability*sell_prices["2"])-action_cost


def compute_EU_full_service(infer: VariableElimination, evidence: Dict, sell_prices: Dict, action_cost):
    # TODO: implement computation of expected utility when Full Service is performed
    #       The phone is cleaned, and the battery and screen are replaced with working ones
    #       This affects several downstream possibilities, ultimately changing the final Sale probability

    # We do not know if phone will be functional afterward, and what will be its final SellValueRange.
    # Use marginalization over functional, and consider all possible SellValueRange
    evidence_copy=evidence.copy()
    evidence_copy["IsDirty"]=0
    evidence_copy["WeakBattery"]=0
    evidence_copy["ScreenDamaged"]=0
    evidence_copy.pop("Functional")
    evidence_copy.pop("SellValueRange")
    probability_table= infer.query(variables=["SellValueRange", "SuccessfulSale"], evidence=evidence_copy)
    LSprobability= probability_table.values[0][1]
    MSprobability= probability_table.values[1][1]
    HSprobability= probability_table.values[2][1]
    return (LSprobability*sell_prices["0"]+ MSprobability*sell_prices["1"]+HSprobability*sell_prices["2"])-action_cost


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print(f"\tpython {sys.argv[0]} in_BN in_eval_dataset")
        return

    in_bn_filename = sys.argv[1]
    in_eval_dataset_filename = sys.argv[2]

    # USE THESE VALUES, DO NOT MODIFY!!!
    action_costs = {
        "none": 0.0,
        "cleaning": 5.0,
        "standard_service": 45.0,
        "full_service": 90.0
    }

    # USE THESE VALUES, DO NOT MODIFY!!!
    sell_price_per_range = {
        "0": 150,
        "1": 350,
        "2": 550,
    }


    data=load_data(in_eval_dataset_filename)

    model = DiscreteBayesianNetwork.load(in_bn_filename, filetype="bif", state_name_type=int)
   
    infer=VariableElimination(model)
    
    no_action_EU_total=0
    no_action_none=0
    
    clean_EU_total=0
    cleaning_no=0
    cleaning_clean=0
    
    standard_EU_total=0
    std_std=0
    std_clean=0
    std_no=0
    
    max_EU_total=0
    max_none=0
    max_clean=0
    max_std=0
    max_full=0

    for index, row in data.iterrows():
        evidence = {
        "IsOld": int(row["IsOld"]),
        "IsPremium": int(row["IsPremium"]),
        "ScreenDamaged": int(row["ScreenDamaged"]),
        "WeakBattery": int(row["WeakBattery"]),
        "IsDirty": int(row["IsDirty"]),
        "Functional": int(row["Functional"]),
        "SellValueRange": int(row["SellValueRange"]),
        }
        
        current_price=sell_price_per_range[str(evidence["SellValueRange"])]
        no_action_EU=compute_EU_no_action(infer, evidence, current_price)
        cleaning_EU=compute_EU_cleaning(infer, evidence, current_price, action_costs["cleaning"])
        standard_EU=compute_EU_std_service(infer, evidence, sell_price_per_range, action_costs["standard_service"])
        full_EU=compute_EU_full_service(infer, evidence, sell_price_per_range, action_costs["full_service"])

        # No Action Policy
        no_action_EU_total+= no_action_EU
        no_action_none+=1

        # Cleaning Policy
        if evidence["IsDirty"]==1:
            cleaning_clean+=1
            clean_EU_total+=cleaning_EU
        else:
            cleaning_no+=1
            clean_EU_total+=no_action_EU

        # Standard Policy
        if evidence["WeakBattery"]==1:
            std_std+=1
            standard_EU_total+= standard_EU
        elif evidence["IsDirty"]==1:
            std_clean+=1
            standard_EU_total+=cleaning_EU
        else:
            standard_EU_total+= no_action_EU
            std_no+=1

        # Max Policy
        max_EU= max(no_action_EU, cleaning_EU, standard_EU, full_EU)
        if max_EU==no_action_EU:
            max_none+=1
        elif max_EU==cleaning_EU:
            max_clean+=1
        elif max_EU== standard_EU:
            max_std+=1
        else:
            max_full+=1
        max_EU_total+=max_EU

    n = len(data)

    print("Average Expected Utility per Policy:")
    print(f"  No Action Policy: {no_action_EU_total / n:.2f}")
    print(f"  Cleaning Policy:  {clean_EU_total / n:.2f}")
    print(f"  Standard Policy:  {standard_EU_total / n:.2f}")
    print(f"  Max Policy:       {max_EU_total / n:.2f}")

    print("\nActions selected per Policy:")
    print(f"  No Action Policy: none=  {no_action_none}")
    print(f"  Cleaning Policy: none=.  {cleaning_no}, cleaning={cleaning_clean}")
    print(f"  Standard Policy: none=.  {std_no}, cleaning={std_clean}, standard={std_std}")
    print(f"  Max Policy: none=.       {max_none}, cleaning={max_clean}, standard={max_std}, full={max_full}")
    # TODO: report the average Expected Values for each policy
    # TODO: report the number of times that each action is executed under each Policy


if __name__ == "__main__":
    main()
