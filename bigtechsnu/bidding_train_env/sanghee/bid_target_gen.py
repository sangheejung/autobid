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

        data=pd.DataFrame()
        for (per, time), group in df.groupby(
            ['deliveryPeriodIndex','timeStepIndex']):
            df_group=pd.DataFrame()
            
            group=group.sort_values(by='pvIndex')
            pvids=group['pvIndex'].unique()
            per_df=np.ones_like(pvids)*per
            time_df=np.ones_like(pvids)*time
            bid1=group[group.adSlot==1].sort_values(by='pvIndex')['bid'].to_numpy()
            rem1=group[group.adSlot==1].sort_values(by='pvIndex')['remainingBudget'].to_numpy()
            bid2=group[group.adSlot==2].sort_values(by='pvIndex')['bid'].to_numpy()
            rem2=group[group.adSlot==2].sort_values(by='pvIndex')['remainingBudget'].to_numpy()
            bid3=group[group.adSlot==3].sort_values(by='pvIndex')['bid'].to_numpy()
            rem3=group[group.adSlot==3].sort_values(by='pvIndex')['remainingBudget'].to_numpy()
            bid4=group.groupby(by="pvIndex").agg({'leastWinningCost':"mean"})['leastWinningCost'].to_numpy()

            
            df_group['deliveryPeriodIndex']=per_df
            df_group['timeStepIndex']=time_df
            df_group['pvIndex']=pvids
            df_group['bid1']=bid1
            df_group['bid2']=bid2
            df_group['bid3']=bid3
            df_group['bid4']=bid4
            df_group['rem1']=rem1
            df_group['rem2']=rem2
            df_group['rem3']=rem3
            

            if time==0:
                data=df_group
            else:
                data=pd.concat([data,df_group])
            
        return data


def generate_rl_data():
    path=input("Saving path:")
    data_loader = RlDataGenerator(path)
    data_loader.batch_generate_rl_data()


if __name__ == '__main__':
    generate_rl_data()
