import os
import pandas as pd
import numpy as np
import warnings
import glob
from sklearn import linear_model as lm

warnings.filterwarnings('ignore')
# Execute in bidding_train_env!

class RlDataGenerator:
    """
    RL Data Generator for RL models.
    Reads raw data and constructs training data suitable for reinforcement learning.
    """

    def __init__(self, savepath):

        self.file_folder_path = "./data/traffic"
        self.training_data_path = "./bidding_train_env/sanghee/data/"+savepath

    def batch_generate_rl_data(self):
        os.makedirs(self.training_data_path, exist_ok=True)
        csv_files = glob.glob(os.path.join(self.file_folder_path, '*.csv'))
        print("# csv files:", len(csv_files))
        training_data_list = []
        for csv_path in csv_files:
            df = pd.read_csv(csv_path)
            df_processed = self._generate_rl_data(df)
            csv_filename = os.path.basename(csv_path)
            trainData_filename = csv_filename.replace('.csv', '-rlData.csv')
            trainData_path = os.path.join(self.training_data_path, trainData_filename)
            df_processed.to_csv(trainData_path, index=False)
            training_data_list.append(df_processed)
            del df, df_processed
            print("END：", csv_path)
        combined_dataframe = pd.concat(training_data_list, axis=0, ignore_index=True)
        combined_dataframe_path = os.path.join(self.training_data_path, "training_data_all-rlData.csv")
        combined_dataframe.to_csv(combined_dataframe_path, index=False)
        print("FINISHED: ", combined_dataframe_path)

    def _generate_rl_data(self, df):
        """
        Construct a DataFrame in reinforcement learning format based on the raw data.

        Args:
            df (pd.DataFrame): The raw data DataFrame.

        Returns:
            pd.DataFrame: The constructed training data in reinforcement learning format.
        """

        training_data_rows = []

        for (
                deliveryPeriodIndex, advertiserNumber, advertiserCategoryIndex, budget,
                CPAConstraint), group in df.groupby(
            ['deliveryPeriodIndex', 'advertiserNumber', 'advertiserCategoryIndex', 'budget', 'CPAConstraint']):

            group = group.sort_values('timeStepIndex')

            group['timeStepIndex_volume'] = group.groupby('timeStepIndex')['timeStepIndex'].transform('size')

            timeStepIndex_volume_sum = group.groupby('timeStepIndex')['timeStepIndex_volume'].first()

            historical_volume = timeStepIndex_volume_sum.cumsum().shift(1).fillna(0).astype(int)
            group['historical_volume'] = group['timeStepIndex'].map(historical_volume)


            group_agg = group.groupby('timeStepIndex').agg({
                'bid': 'mean',
                'leastWinningCost': 'mean',
                'conversionAction': 'mean',
                'cost': 'sum',
                'xi': 'mean',
                'pValue': 'mean',
                'timeStepIndex_volume': 'first'
            }).reset_index()
            group = group.merge(group_agg, on='timeStepIndex', suffixes=('', '_agg'))

            realAllCost = (group['isExposed'] * group['cost']).sum()
            realAllConversion = group['conversionAction'].sum()
            allcontrew=(group['isExposed'] * group['pValue']).sum()
            realcpa=realAllCost/realAllConversion if realAllConversion>0 else 0
            currcost, currconv, currcpa=0, 0, 0
            alpha, alpha_new=0, 0
            cumcostvol, cuminvvol=0, 0
            allvol=group_agg['timeStepIndex_volume'].sum()
            avgpv=group['pValue'].mean()
        

            for timeStepIndex in group['timeStepIndex'].unique():

                current_timeStepIndex_data = group[group['timeStepIndex'] == timeStepIndex]
                current_timeStepIndex_data.fillna(0, inplace=True)
                state_features = current_timeStepIndex_data.iloc[0].to_dict()
                X=np.expand_dims(current_timeStepIndex_data['pValue'].to_numpy(),axis=1)
                y=current_timeStepIndex_data['bid']/CPAConstraint
                res=lm.LinearRegression(fit_intercept=False).fit(X,y)
                alpha_new=res.coef_[0]
                score=res.score(X,y)
                if score<0.7: alpha_new=999
                allcontrew -=(current_timeStepIndex_data['isExposed']*current_timeStepIndex_data['pValue']).sum()

                if timeStepIndex>0:
                    timeStepIndexNum = 48
                    budget = current_timeStepIndex_data['budget'].iloc[0]
                    remainingBudget = current_timeStepIndex_data['remainingBudget'].iloc[0]
                    timeleft = (timeStepIndexNum - timeStepIndex) / timeStepIndexNum
                    bgtleft = remainingBudget / budget if budget > 0 else 0
                    spend_speed=cumcostvol/cuminvvol/budget
                    absbgtleft=remainingBudget/30000

                    status = (
                        timeleft, bgtleft, absbgtleft,
                        currcpa/CPAConstraint, spend_speed, alpha
                    )
                    allcontrew+=current_timeStepIndex_data['conversionAction'].sum()
                    greturn=min(CPAConstraint/realcpa,1)**2*allcontrew*500000/allvol/50
                    done = 1 if timeStepIndex == timeStepIndexNum - 1 or current_timeStepIndex_data['isEnd'].iloc[
                        0] == 1 else 0

                    training_data_rows.append({
                        'deliveryPeriodIndex': deliveryPeriodIndex,
                        'advertiserNumber': advertiserNumber,
                        'advertiserCategoryIndex': advertiserCategoryIndex,
                        'budget': budget,
                        'CPAConstraint': CPAConstraint,
                        'timeStepIndex': timeStepIndex,
                        'state': status,
                        'result':result,
                        'action': alpha_new-alpha if alpha_new<999 and alpha<999 else 999,
                        'reward_continuous': greturn,
                        'done': done
                    })
                
                currvol, currwins=state_features['timeStepIndex_volume_agg'], current_timeStepIndex_data['xi'].sum()
                alpha=alpha_new
                instconv=current_timeStepIndex_data['conversionAction'].sum()
                currcost+=current_timeStepIndex_data['cost'].sum()
                currconv+=instconv
                currcpa=currcost/currconv if currconv>0 else 0
                cumcostvol+=current_timeStepIndex_data['cost'].sum()/currvol
                cuminvvol+=1/currvol
                slots= [current_timeStepIndex_data[current_timeStepIndex_data['adSlot']==1], current_timeStepIndex_data[current_timeStepIndex_data['adSlot']==2], current_timeStepIndex_data[current_timeStepIndex_data['adSlot']==3] ]
                avgslot=(len(slots[0])+len(slots[1])*0.8+len(slots[2])*0.5)/currvol
                pvmean, pvstd, psmean, pvstd=state_features['pValue_agg'], current_timeStepIndex_data['pValue'].std(), current_timeStepIndex_data['pValueSigma'].mean(),current_timeStepIndex_data['pValueSigma'].std()
                winrate=currwins/currvol
                second_alp=[]
                instcpa=current_timeStepIndex_data['cost'].sum()/instconv if instconv>0 else 0
                for s in slots:
                    exposed=s[s['isExposed']==1]
                    if len(exposed)>0:
                        second_alp.append((exposed['cost']/(exposed['pValue']*CPAConstraint)).mean())
                    else: second_alp.append(0)
                lost=current_timeStepIndex_data[current_timeStepIndex_data['adSlot']==0]
                lost=lost[lost['pValue']>0]
                if len(lost)==0: 
                    lost_alp10, lost_alp30= 0, 0
                else:
                    lost['alp']=lost['leastWinningCost']/(lost['pValue']*CPAConstraint)
                    lost=lost.sort_values(by='alp')
                    lost_alp10, lost_alp30 = lost['alp'].iloc[int(len(lost)*0.1)], lost['alp'].iloc[int(len(lost)*0.3)] 
                
                result=(pvmean, pvstd, psmean, pvstd, instcpa/CPAConstraint, winrate, avgslot, currvol/100000,  second_alp[0], second_alp[1], second_alp[2],lost_alp10,lost_alp30 )

            training_data = pd.DataFrame(training_data_rows)
            training_data = training_data.sort_values(by=['deliveryPeriodIndex', 'advertiserNumber', 'timeStepIndex'])

            training_data.loc[training_data['done'] == 1, 'reward_continuous'] = 0
        return training_data


def generate_rl_data():
    path=input("Saving path:")
    data_loader = RlDataGenerator(path)
    data_loader.batch_generate_rl_data()


if __name__ == '__main__':
    generate_rl_data()
