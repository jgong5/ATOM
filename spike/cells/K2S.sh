# K2S: cell K2P (K2's recipe from Perry's launcher, at this tree) with the run's setting (spike/send_floor/queue.sh) alone
# setting COMPASS_SEND_FLOOR and COMPASS_PP_QUIET (COMPASS_CA_TAR_CUT stays on, as K2's COMPASS_NER_WIDE=1 needs it):
# the switch rounds compare them on K2's recipe.
K2_SETTING=1
. "$(dirname "${BASH_SOURCE[0]}")/K2P.sh"
