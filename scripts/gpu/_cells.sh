# Key-fix cell table (docs/keyfix_experiment.md), shared by 14_qwen_keyfix.sh
# and 16_qwen_ppl.sh. Source it; cell_flags <cell> prints the recorder flags.
cell_flags() {
  case "$1" in
    plain)  echo "" ;;
    g32)    echo "--key-group 32" ;;
    pre)    echo "--pre-rope-keys" ;;
    g32pre) echo "--key-group 32 --pre-rope-keys" ;;
    pp)     echo "--protect-prefix -1" ;;
    g32pp)  echo "--key-group 32 --protect-prefix -1" ;;
    pk2)    echo "--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook kmeans --prefix-bits 2" ;;
    pk3)    echo "--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook kmeans --prefix-bits 3" ;;
    pm3)    echo "--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 3" ;;
    pm4)    echo "--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 4" ;;
    # pm4 minus group scaling: 4-bit min-max prompt codebook, generated keys on the
    # fixed Lloyd-Max codebook. Tells whether g32 is still needed once the prompt is fixed.
    pm4nog) echo "--pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 4" ;;
    # pm4 plus the same 32-token min-max scaling on the values (the value-side control).
    pm4vg)  echo "--key-group 32 --value-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 4" ;;
    *) echo "unknown cell '$1' (plain|g32|pre|g32pre|pp|g32pp|pk2|pk3|pm3|pm4|pm4nog|pm4vg)" >&2; exit 2 ;;
  esac
}
