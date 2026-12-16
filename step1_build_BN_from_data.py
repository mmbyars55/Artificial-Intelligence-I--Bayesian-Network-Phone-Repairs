
"""
# ===============================================
#  Created by: Kenny Davila Castellanos
#              for CSC 380/480
#
#  MODIFIED BY: Matt Byars
# ===============================================
"""

import sys

# The main Bayesian Network
from pgmpy.models import DiscreteBayesianNetwork
# The Conditional Probability Tables
from pgmpy.factors.discrete import TabularCPD
import pandas as pd


def load_data(in_dataset_filename):
    data_frame=pd.read_csv(in_dataset_filename)
    data_frame= data_frame.replace({"No": 0,
                                    "Yes":1,
                                    "Low":0,
                                    "Medium":1,
                                    "High":2})
    return data_frame


def create_empty_model():
    model=DiscreteBayesianNetwork([("IsOld", "IsDirty"),
                                  ("IsOld", "ScreenDamaged"),
                                  ("IsOld", "WeakBattery"),
                                  ("IsPremium", "WeakBattery"),
                                  ("IsPremium", "SellValueRange"),
                                  ("IsDirty", "SuccessfulSale"),
                                  ("ScreenDamaged", "Functional"),
                                  ("WeakBattery", "Functional"),
                                  ("Functional", "SuccessfulSale"),
                                  ("Functional", "SellValueRange"),
                                  ("SellValueRange", "SuccessfulSale")]

    )
    return model


def populate_model(bn_model, dataset):
    total=len(dataset)
    isOldYes= (dataset["IsOld"]==1).sum()
    isOldNo= (dataset["IsOld"]==0).sum()
    cpd_IsOld= TabularCPD("IsOld",2, [[(isOldNo +1)/(total +2)], [(isOldYes+1)/(total+2)]])

    isPremiumYes=(dataset["IsPremium"]==1).sum()
    isPremiumNo= (dataset["IsPremium"]==0).sum()

    cpd_IsPremium= TabularCPD("IsPremium", 2, [[(isPremiumNo+1)/(total +2)], [(isPremiumYes +1)/(total +2)]])

    isOldYesSubset= dataset[dataset["IsOld"]==1]
    isOldNoSubset= dataset[dataset["IsOld"]==0]
    countYDirtyYOld= (isOldYesSubset["IsDirty"]==1).sum()
    countNDirtyYOld= (isOldYesSubset["IsDirty"]==0).sum()
    countYDirtyNOld= (isOldNoSubset["IsDirty"]==1).sum()
    countNDirtyNOld= (isOldNoSubset["IsDirty"]==0).sum()

    cpd_IsDirty= TabularCPD("IsDirty",2, values=[[(countNDirtyNOld+1)/(len(isOldNoSubset)+2), (countNDirtyYOld+1)/(len(isOldYesSubset)+2)],
                                         [ (countYDirtyNOld+1)/(len(isOldNoSubset)+2), (countYDirtyYOld+1)/(len(isOldYesSubset)+2)]],
                                         evidence=["IsOld"],
                                         evidence_card=[2])
    
    countYScreenYOld=(isOldYesSubset["ScreenDamaged"]==1).sum()
    countYScreenNOld=(isOldNoSubset["ScreenDamaged"]==1).sum()
    countNScreenNOld=(isOldNoSubset["ScreenDamaged"]==0).sum()
    countNScreenYOld=(isOldYesSubset["ScreenDamaged"]==0).sum()

    cpd_Screen= TabularCPD("ScreenDamaged",2,values=[[(countNScreenNOld+1)/(len(isOldNoSubset)+2), (countNScreenYOld+1)/(len(isOldYesSubset)+2)],
                                                     [(countYScreenNOld+1)/(len(isOldNoSubset)+2), (countYScreenYOld+1)/(len(isOldYesSubset)+2)]],
                                                     evidence=["IsOld"],
                                                     evidence_card=[2])
    
    IsOldNIsPremiumN= isOldNoSubset[isOldNoSubset["IsPremium"]==0]
    IsOldNIsPremiumY= isOldNoSubset[isOldNoSubset["IsPremium"]==1]
    IsOldYIsPremiumN= isOldYesSubset[isOldYesSubset["IsPremium"]==0]
    IsOldYIsPremiumY= isOldYesSubset[isOldYesSubset["IsPremium"]==1]

    countWeakNOldNPremiumN=(IsOldNIsPremiumN["WeakBattery"]==0).sum()
    countWeakYOldNPremiumN=(IsOldNIsPremiumN["WeakBattery"]==1).sum()
    countWeakNOldNPremiumY=(IsOldNIsPremiumY["WeakBattery"]==0).sum()
    countWeakYOldNPremiumY=(IsOldNIsPremiumY["WeakBattery"]==1).sum()
    countWeakNOldYPremiumN=(IsOldYIsPremiumN["WeakBattery"]==0).sum()
    countWeakYOldYPremiumN=(IsOldYIsPremiumN["WeakBattery"]==1).sum()
    countWeakNOldYPremiumY=(IsOldYIsPremiumY["WeakBattery"]==0).sum()
    countWeakYOldYPremiumY=(IsOldYIsPremiumY["WeakBattery"]==1).sum()

    cpd_WeakBattery= TabularCPD("WeakBattery", 2, values=[[(countWeakNOldNPremiumN+1)/(len(IsOldNIsPremiumN)+2), (countWeakNOldNPremiumY+1)/(len(IsOldNIsPremiumY)+2), (countWeakNOldYPremiumN+1)/(len(IsOldYIsPremiumN)+2), (countWeakNOldYPremiumY+1)/(len(IsOldYIsPremiumY)+2)],
                                                          [(countWeakYOldNPremiumN+1)/(len(IsOldNIsPremiumN)+2), (countWeakYOldNPremiumY+1)/(len(IsOldNIsPremiumY)+2), (countWeakYOldYPremiumN+1)/(len(IsOldYIsPremiumN)+2), (countWeakYOldYPremiumY+1)/(len(IsOldYIsPremiumY)+2)]],
                                                          evidence=["IsOld", "IsPremium"],
                                                          evidence_card=[2,2])

    isScreenYesSubset= dataset[dataset["ScreenDamaged"]==1]
    isScreenNoSubset= dataset[dataset["ScreenDamaged"]==0]
    IsScreenNIsWeakN= isScreenNoSubset[isScreenNoSubset["WeakBattery"]==0]
    IsScreenNIsWeakY= isScreenNoSubset[isScreenNoSubset["WeakBattery"]==1]
    IsScreenYIsWeakN= isScreenYesSubset[isScreenYesSubset["WeakBattery"]==0]
    IsScreenYIsWeakY= isScreenYesSubset[isScreenYesSubset["WeakBattery"]==1]

    countFunctionalNScreenNWeakN=(IsScreenNIsWeakN["Functional"]==0).sum()
    countFunctionalYScreenNWeakN=(IsScreenNIsWeakN["Functional"]==1).sum()
    countFunctionalNScreenNWeakY=(IsScreenNIsWeakY["Functional"]==0).sum()
    countFunctionalYScreenNWeakY=(IsScreenNIsWeakY["Functional"]==1).sum()
    countFunctionalNScreenYWeakN=(IsScreenYIsWeakN["Functional"]==0).sum()
    countFunctionalYScreenYWeakN=(IsScreenYIsWeakN["Functional"]==1).sum()
    countFunctionalNScreenYWeakY=(IsScreenYIsWeakY["Functional"]==0).sum()
    countFunctionalYScreenYWeakY=(IsScreenYIsWeakY["Functional"]==1).sum()

    cpd_Functional= TabularCPD("Functional", 2, values=[[(countFunctionalNScreenNWeakN+1)/(len(IsScreenNIsWeakN)+2), (countFunctionalNScreenNWeakY+1)/(len(IsScreenNIsWeakY)+2), (countFunctionalNScreenYWeakN+1)/(len(IsScreenYIsWeakN)+2), (countFunctionalNScreenYWeakY+1)/(len(IsScreenYIsWeakY)+2)],
                                                        [(countFunctionalYScreenNWeakN+1)/(len(IsScreenNIsWeakN)+2), (countFunctionalYScreenNWeakY+1)/(len(IsScreenNIsWeakY)+2), (countFunctionalYScreenYWeakN+1)/(len(IsScreenYIsWeakN)+2), (countFunctionalYScreenYWeakY+1)/(len(IsScreenYIsWeakY)+2)]],
                                                          evidence=["ScreenDamaged", "WeakBattery"],
                                                          evidence_card=[2,2])

    isPremiumYesSubset= dataset[dataset["IsPremium"]==1]
    isPremiumNoSubset= dataset[dataset["IsPremium"]==0]
    IsPremiumNIsFuncN= isPremiumNoSubset[isPremiumNoSubset["Functional"]==0]
    IsPremiumNIsFuncY= isPremiumNoSubset[isPremiumNoSubset["Functional"]==1]
    IsPremiumYIsFuncN= isPremiumYesSubset[isPremiumYesSubset["Functional"]==0]
    IsPremiumYIsFuncY= isPremiumYesSubset[isPremiumYesSubset["Functional"]==1]

    countSellLPremiumNFuncN=(IsPremiumNIsFuncN["SellValueRange"]==0).sum()
    countSellMPremiumNFuncN=(IsPremiumNIsFuncN["SellValueRange"]==1).sum()
    countSellHPremiumNFuncN=(IsPremiumNIsFuncN["SellValueRange"]==2).sum()
    countSellLPremiumNFuncY=(IsPremiumNIsFuncY["SellValueRange"]==0).sum()
    countSellMPremiumNFuncY=(IsPremiumNIsFuncY["SellValueRange"]==1).sum()
    countSellHPremiumNFuncY=(IsPremiumNIsFuncY["SellValueRange"]==2).sum()
    countSellLPremiumYFuncN=(IsPremiumYIsFuncN["SellValueRange"]==0).sum()
    countSellMPremiumYFuncN=(IsPremiumYIsFuncN["SellValueRange"]==1).sum()
    countSellHPremiumYFuncN=(IsPremiumYIsFuncN["SellValueRange"]==2).sum()
    countSellLPremiumYFuncY=(IsPremiumYIsFuncY["SellValueRange"]==0).sum()
    countSellMPremiumYFuncY=(IsPremiumYIsFuncY["SellValueRange"]==1).sum()
    countSellHPremiumYFuncY=(IsPremiumYIsFuncY["SellValueRange"]==2).sum()

    cpd_SellValueRange= TabularCPD("SellValueRange", 3, values=[
        [(countSellLPremiumNFuncN+1)/(len(IsPremiumNIsFuncN)+3), (countSellLPremiumNFuncY+1)/(len(IsPremiumNIsFuncY)+3), (countSellLPremiumYFuncN+1)/(len(IsPremiumYIsFuncN)+3), (countSellLPremiumYFuncY+1)/(len(IsPremiumYIsFuncY)+3)],
        [(countSellMPremiumNFuncN+1)/(len(IsPremiumNIsFuncN)+3), (countSellMPremiumNFuncY+1)/(len(IsPremiumNIsFuncY)+3), (countSellMPremiumYFuncN+1)/(len(IsPremiumYIsFuncN)+3), (countSellMPremiumYFuncY+1)/(len(IsPremiumYIsFuncY)+3)],
        [(countSellHPremiumNFuncN+1)/(len(IsPremiumNIsFuncN)+3), (countSellHPremiumNFuncY+1)/(len(IsPremiumNIsFuncY)+3), (countSellHPremiumYFuncN+1)/(len(IsPremiumYIsFuncN)+3), (countSellHPremiumYFuncY+1)/(len(IsPremiumYIsFuncY)+3)]],
        evidence=["IsPremium", "Functional"],
        evidence_card=[2,2])

    isDirtyYesSubset= dataset[dataset["IsDirty"]==1]
    isDirtyNoSubset= dataset[dataset["IsDirty"]==0]
    IsDirtyNIsFuncN= isDirtyNoSubset[isDirtyNoSubset["Functional"]==0]
    IsDirtyNIsFuncY= isDirtyNoSubset[isDirtyNoSubset["Functional"]==1]
    IsDirtyYIsFuncN= isDirtyYesSubset[isDirtyYesSubset["Functional"]==0]
    IsDirtyYIsFuncY= isDirtyYesSubset[isDirtyYesSubset["Functional"]==1]

    DirtyNFuncNSellL= IsDirtyNIsFuncN[IsDirtyNIsFuncN["SellValueRange"]==0]
    DirtyNFuncNSellM= IsDirtyNIsFuncN[IsDirtyNIsFuncN["SellValueRange"]==1]
    DirtyNFuncNSellH= IsDirtyNIsFuncN[IsDirtyNIsFuncN["SellValueRange"]==2]
    DirtyNFuncYSellL= IsDirtyNIsFuncY[IsDirtyNIsFuncY["SellValueRange"]==0]
    DirtyNFuncYSellM= IsDirtyNIsFuncY[IsDirtyNIsFuncY["SellValueRange"]==1]
    DirtyNFuncYSellH= IsDirtyNIsFuncY[IsDirtyNIsFuncY["SellValueRange"]==2]
    DirtyYFuncNSellL= IsDirtyYIsFuncN[IsDirtyYIsFuncN["SellValueRange"]==0]
    DirtyYFuncNSellM= IsDirtyYIsFuncN[IsDirtyYIsFuncN["SellValueRange"]==1]
    DirtyYFuncNSellH= IsDirtyYIsFuncN[IsDirtyYIsFuncN["SellValueRange"]==2]
    DirtyYFuncYSellL= IsDirtyYIsFuncY[IsDirtyYIsFuncY["SellValueRange"]==0]
    DirtyYFuncYSellM= IsDirtyYIsFuncY[IsDirtyYIsFuncY["SellValueRange"]==1]
    DirtyYFuncYSellH= IsDirtyYIsFuncY[IsDirtyYIsFuncY["SellValueRange"]==2]

    countSaleNDirtyNFuncNSellL=(DirtyNFuncNSellL["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncNSellL=(DirtyNFuncNSellL["SuccessfulSale"]==1).sum()
    countSaleNDirtyNFuncNSellM=(DirtyNFuncNSellM["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncNSellM=(DirtyNFuncNSellM["SuccessfulSale"]==1).sum()
    countSaleNDirtyNFuncNSellH=(DirtyNFuncNSellH["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncNSellH=(DirtyNFuncNSellH["SuccessfulSale"]==1).sum()
    countSaleNDirtyNFuncYSellL=(DirtyNFuncYSellL["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncYSellL=(DirtyNFuncYSellL["SuccessfulSale"]==1).sum()
    countSaleNDirtyNFuncYSellM=(DirtyNFuncYSellM["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncYSellM=(DirtyNFuncYSellM["SuccessfulSale"]==1).sum()
    countSaleNDirtyNFuncYSellH=(DirtyNFuncYSellH["SuccessfulSale"]==0).sum()
    countSaleYDirtyNFuncYSellH=(DirtyNFuncYSellH["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncNSellL=(DirtyYFuncNSellL["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncNSellL=(DirtyYFuncNSellL["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncNSellM=(DirtyYFuncNSellM["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncNSellM=(DirtyYFuncNSellM["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncNSellH=(DirtyYFuncNSellH["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncNSellH=(DirtyYFuncNSellH["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncYSellL=(DirtyYFuncYSellL["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncYSellL=(DirtyYFuncYSellL["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncYSellM=(DirtyYFuncYSellM["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncYSellM=(DirtyYFuncYSellM["SuccessfulSale"]==1).sum()
    countSaleNDirtyYFuncYSellH=(DirtyYFuncYSellH["SuccessfulSale"]==0).sum()
    countSaleYDirtyYFuncYSellH=(DirtyYFuncYSellH["SuccessfulSale"]==1).sum()

    cpd_SuccessfulSale= TabularCPD("SuccessfulSale", 2, values=[
        [(countSaleNDirtyNFuncNSellL+1)/(len(DirtyNFuncNSellL)+2), (countSaleNDirtyNFuncNSellM+1)/(len(DirtyNFuncNSellM)+2), (countSaleNDirtyNFuncNSellH+1)/(len(DirtyNFuncNSellH)+2),
         (countSaleNDirtyNFuncYSellL+1)/(len(DirtyNFuncYSellL)+2), (countSaleNDirtyNFuncYSellM+1)/(len(DirtyNFuncYSellM)+2), (countSaleNDirtyNFuncYSellH+1)/(len(DirtyNFuncYSellH)+2),
         (countSaleNDirtyYFuncNSellL+1)/(len(DirtyYFuncNSellL)+2), (countSaleNDirtyYFuncNSellM+1)/(len(DirtyYFuncNSellM)+2), (countSaleNDirtyYFuncNSellH+1)/(len(DirtyYFuncNSellH)+2),
         (countSaleNDirtyYFuncYSellL+1)/(len(DirtyYFuncYSellL)+2), (countSaleNDirtyYFuncYSellM+1)/(len(DirtyYFuncYSellM)+2), (countSaleNDirtyYFuncYSellH+1)/(len(DirtyYFuncYSellH)+2)],
        [(countSaleYDirtyNFuncNSellL+1)/(len(DirtyNFuncNSellL)+2), (countSaleYDirtyNFuncNSellM+1)/(len(DirtyNFuncNSellM)+2), (countSaleYDirtyNFuncNSellH+1)/(len(DirtyNFuncNSellH)+2),
         (countSaleYDirtyNFuncYSellL+1)/(len(DirtyNFuncYSellL)+2), (countSaleYDirtyNFuncYSellM+1)/(len(DirtyNFuncYSellM)+2), (countSaleYDirtyNFuncYSellH+1)/(len(DirtyNFuncYSellH)+2),
         (countSaleYDirtyYFuncNSellL+1)/(len(DirtyYFuncNSellL)+2), (countSaleYDirtyYFuncNSellM+1)/(len(DirtyYFuncNSellM)+2), (countSaleYDirtyYFuncNSellH+1)/(len(DirtyYFuncNSellH)+2),
         (countSaleYDirtyYFuncYSellL+1)/(len(DirtyYFuncYSellL)+2), (countSaleYDirtyYFuncYSellM+1)/(len(DirtyYFuncYSellM)+2), (countSaleYDirtyYFuncYSellH+1)/(len(DirtyYFuncYSellH)+2)]],
        evidence=["IsDirty", "Functional", "SellValueRange"],
        evidence_card=[2,2,3])

    print(cpd_IsOld)
    print(cpd_IsPremium)
    print(cpd_IsDirty)
    print(cpd_Screen)
    print(cpd_WeakBattery)
    print(cpd_Functional)
    print(cpd_SellValueRange)
    print(cpd_SuccessfulSale)

    bn_model.add_cpds(cpd_IsOld, cpd_IsPremium, cpd_IsDirty, cpd_Screen, cpd_WeakBattery, cpd_Functional, cpd_SellValueRange, cpd_SuccessfulSale)


    print(f"model is valid: {bn_model.check_model()}")
    pass


def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print(f"\tpython {sys.argv[0]} in_dataset out_BN")
        return

    in_dataset_filename = sys.argv[1]
    out_BN_filename = sys.argv[2]

    # Load the data from file.
    # TODO: modify the function being called here!
    dataset = load_data(in_dataset_filename)

    # Build an empty BN based on the assumed dependencies.
    # TODO: modify the function being called here!
    bn_model = create_empty_model()

    # Use the data to create the CPTs, and populate the network accordingly
    # TODO: modify the function being called here!
    populate_model(bn_model, dataset)

    # TODO: save the model to the output file (out_BN_filename)
    #       remember to use .bif extension to save it in that format
    #       which is a text-based format that can be inspected using text editors
    bn_model.save(out_BN_filename, filetype="bif")


if __name__ == "__main__":
    main()
