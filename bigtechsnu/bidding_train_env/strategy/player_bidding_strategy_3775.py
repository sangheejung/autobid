import pandas as pd
import os
import numpy as np

from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
from scipy.stats import lognorm

class Landscape:
    def __init__(self, len_list=3):
        self.len_list = len_list

        self.u_k = np.array([1.0,0.8,0.5])
        assert len(self.u_k) == self.len_list
        np_s = []
        
        self.mus, self.sigmas, self.scales = [-4.5286828604180736,-4.679841487761919 ,-4.781271343222324], \
            [ 0.5132828315465198, 0.5024009466419112,0.4719037346859861],\
        [0.010794885083489447, 0.00928048484090217, 0.008385331553518567]

        self.Phi_list = self.getPhi_FP(np.linspace(0.00001, 0.05, 10000))
        (self.f_list, self.F_list, self.f2_list, self.Phi_list) = self._get3dist(np.linspace(0.00001, 0.05, 10000))

    def _getPdfDrv(self, k, score):
        return np.exp(-(np.log(score) - self.mus[k]) ** 2 / (2 * self.sigmas[k] ** 2)) \
                / (-score * score * self.sigmas[k] * np.sqrt(2 * np.pi)) *\
               (1 + (np.log(score) - self.mus[k]) / self.sigmas[k] ** 2)

    def getWinRate(self, k, score):
        if k == 0:
            return lognorm.cdf(score, self.sigmas[k], scale=self.scales[k])
        return lognorm.cdf(score, self.sigmas[k], scale=self.scales[k]) \
            - lognorm.cdf(score, self.sigmas[k - 1], scale=self.scales[k - 1])

    def getWinRateDrv(self, k, score):
        if k == 0:
            return lognorm.pdf(score, self.sigmas[k], scale=self.scales[k])
        return (lognorm.pdf(score, self.sigmas[k], scale=self.scales[k])
                      - lognorm.pdf(score, self.sigmas[k - 1], scale=self.scales[k - 1]))

    def getPhi_FP(self, score):
        nume = 0
        deno = 0
        for k in range(self.len_list):
            nume += self.u_k[k] * self.getWinRate(k, score)
            deno += self.u_k[k] * self.getWinRateDrv(k, score)
        return nume / deno

    def _get3dist(self, score):
        F, f, f2 = 0, 0, 0
        for k in range(1, self.len_list):
            F += (self.u_k[k-1] - self.u_k[k]) * lognorm.cdf(score, self.sigmas[k-1], scale=self.scales[k-1])
            f += (self.u_k[k-1] - self.u_k[k]) * lognorm.pdf(score, self.sigmas[k-1], scale=self.scales[k-1])
            f2 += (self.u_k[k-1] - self.u_k[k]) * self._getPdfDrv(k-1, score)
        F += self.u_k[-1] * lognorm.cdf(score, self.sigmas[-1], scale=self.scales[-1])
        f += self.u_k[-1] * lognorm.pdf(score, self.sigmas[-1], scale=self.scales[-1])
        f2 += self.u_k[-1] * self._getPdfDrv(-1, score)
        return (f, F, f2, F / f)

    def getNewtonBid(self, val, r, lda):
        max_it = 0
        b = val
        b0 = b
        while True:
            if b * r >= 0.05:
                b0 = b * 0.5
            else:
                f = self.f_list[int(b * r / 0.05 * 10000)]
                F = self.F_list[int(b * r / 0.05 * 10000)]
                f2 = self.f2_list[int(b * r / 0.05 * 10000)]
                nume = (val - b * lda) * r - lda * F / f
                deno = lda * r * (f2 * F / f ** 2 - 2)
                if deno == 0:
                    break
                b0 = b - nume / deno
                if b0 < 0:
                    b0 = b * 1.2
            if abs(b0 - b) < 0.00001 or max_it >= 100:
                break
            b = b0
            max_it += 1
        return (b0 + b) / 2, max_it

class PlayerBiddingStrategy(BaseBiddingStrategy):
    """
    OnlineLpBidding Strategy
    """

    def __init__(self, budget=3000, name="NaiveBiddingStrategy", cpa=100, category=1):
        super().__init__(budget, name, cpa, category)
        file_name = os.path.dirname(os.path.realpath(__file__))
        dir_name = os.path.dirname(file_name)
        dir_name = os.path.dirname(dir_name)
        self.category = category
        self.landscape=Landscape()

    def reset(self):
        self.remaining_budget = self.budget

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """
        Bids for all the opportunities in a delivery period

        parameters:
         @timeStepIndex: the index of the current decision time step.
         @pValues: the conversion action probability.
         @pValueSigmas: the prediction probability uncertainty.
         @historyPValueInfo: the history predicted value and uncertainty for each opportunity.
         @historyBid: the advertiser's history bids for each opportunity.
         @historyAuctionResult: the history auction results for each opportunity.
         @historyImpressionResult: the history impression result for each opportunity.
         @historyLeastWinningCosts: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """
        if timeStepIndex==0:
            bids=self.cpa*pValues
        else:
            lwc=np.mean(historyLeastWinningCost[-1])
            # if timeStepIndex%8==0:
            #     lwc*=1.2

            alpha=1.2*lwc/(np.mean(pValues)*self.cpa)
            start=min(2*(alpha/1.33)**1.5,1.8)
            bids=[]
            for pv in pValues:
                if pv==0:
                    bids.append(0)
                else:
                    bid=self.landscape.getNewtonBid(pv,lwc,1/(start*self.cpa))
                    bids.append(bid[0])
            # print(bids)
            bids=np.array(bids)
        return bids
