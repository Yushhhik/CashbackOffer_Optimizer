import pandas as pd
from src.ml_optimizer import optimize_ml
from src.optimizer import expand_segment_offers
from src.constraints import validate_constraints


def test_ml_optimizer():
    users = pd.DataFrame({'user_id':[1,2], 'segment':['a','a']})
    categories = pd.DataFrame({'category_id':[10], 'eligible':[1], 'm_c':[.1], 'r_max_pct':[2]})
    base = pd.DataFrame({'user_id':[1,2], 'category_id':[10,10], 'monthly_base':[100,100]})
    uplift = base[['user_id','category_id']].merge(pd.DataFrame({'rate_pct':[1,2]}),how='cross')
    uplift['cate_pred'] = 100
    uplift['pred_spend_without_offer'] = 100
    uplift['m_c'] = .1
    result = optimize_ml(uplift,base,users,categories,10,[1,2],min_rows=2,safety_margin=0)
    sub = expand_segment_offers(result.segment_offers,users)
    assert len(sub)==2
    assert set(sub.rate_pct)=={1}
    assert result.spent==6
    assert abs(result.expected_score-51.6)<1e-8
    assert validate_constraints(sub,users,categories,min_rows=1)==[]
    assert validate_constraints(sub.iloc[:1],users,categories,min_rows=1)
