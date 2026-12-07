from mc_rl.expert import Expert
from mc_rl.tasks import get_task
expert = Expert()
expert.reset(get_task("eat"))
state={"wooden_sword":1,"hand":"wooden_sword","yaw":90,"pitch":-45,"stuck":2}
cow={"name":"Cow","dx":-1.82075,"dy":3.0,"dz":-.05419}
assert expert.hunt(state,{"entities":[cow],"ray":{"hit":"block","type":"dirt","distance":1.83848}}) == "chop"
assert expert.hunt(state,{"entities":[cow],"ray":{"hit":"entity","type":"Cow","distance":1.83848}}) == "attack"
print("OCCLUDED_COW_REGRESSION_PASSED")

