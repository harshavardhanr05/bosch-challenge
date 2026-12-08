# Keyword flag review

config_hash `42a807009abd`. Every template matched by each keyword rule. Edit `parse.keyword_rules` in config/bgl.yaml if a row is wrong.

## is_corrected_err (rule `corrected_err`): 27 templates, 214,011 lines

| event_id | lines | level | template |
| --- | --- | --- | --- |
| 1 | 105,924 | INFO | `instruction cache parity error corrected` |
| 4 | 33,939 | INFO | `<NUM> ddr errors(s) detected and corrected on rank <NUM>, symbol <NUM>, bit <NUM>` |
| 7 | 28,485 | INFO | `total of <*> ddr error(s) detected and corrected` |
| 56 | 10,477 | INFO | `<NUM> torus receiver <*> input pipe error(s) (dcr <HEX>) detected and corrected` |
| 306 | 10,434 | INFO | `<NUM> ddr error(s) detected and corrected on rank <NUM>, symbol <NUM> over <NUM> seconds` |
| 307 | 10,415 | INFO | `total of <*> ddr error(s) detected and corrected over <NUM> seconds` |
| 5 | 4,734 | INFO | `<NUM> <*> <*> error(s) (dcr <HEX>) detected and corrected` |
| 305 | 3,512 | INFO | `<NUM> torus receiver <*> input pipe error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |
| 308 | 1,499 | INFO | `<NUM> L3 <*> error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |
| 138 | 1,322 | FATAL | `external input interrupt (unit=<HEX> bit=<HEX>): torus sender <*> retransmission error was corrected` |
| 122 | 1,217 | INFO | `<NUM> torus <*> <*> <*> error(s) (dcr <HEX>) detected and corrected` |
| 357 | 571 | INFO | `<HEX> torus sender <*> retransmission error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |
| 354 | 478 | INFO | `<NUM> torus <*> <*> <*> error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |
| 8 | 306 | INFO | `<HEX> L3 EDRAM error(s) (dcr <HEX>) detected and corrected` |
| 263 | 197 | INFO | `ddr: Unable to steer rank=<NUM>, symbol=<NUM> - rank is already steering symbol <NUM>. Due to multiple symbols` |
| 87 | 94 | FATAL | `number of correctable errors detected in L3 <*>` |
| 81 | 94 | FATAL | `correctable error detected in directory <NUM>......<NUM>` |
| 83 | 94 | FATAL | `correctable error detected in EDRAM bank <NUM>.....<NUM>` |
| 391 | 57 | INFO | `external input interrupt (unit=<HEX> bit=<HEX>): number of corrected SRAM errors has exceeded threshold, suppr` |
| 108 | 47 | FATAL | `correctable error.....<NUM>` |
| 139 | 39 | INFO | `external input interrupt (unit=<HEX> bit=<HEX>): number of corrected SRAM errors has exceeded threshold` |
| 123 | 26 | INFO | `<*> correctable errors exceeds threshold (iar <HEX> lr <HEX>)` |
| 150 | 22 | INFO | `ddr: Unable to steer rank=<NUM>, symbol=<NUM> - rank is already steering symbol <NUM>. Due to multiple symbols` |
| 378 | 15 | INFO | `<HEX> L3 EDRAM error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |
| 177 | 10 | INFO | `<HEX> torus receiver z+ input pipe error(s) (dcr <HEX>) detected and corrected` |
| 388 | 2 | INFO | `<HEX> ddr error(s) detected and corrected on rank <NUM>, symbol <NUM> over <NUM> seconds` |
| 398 | 1 | INFO | `<NUM> torus non-crc error(s) (dcr <HEX>) detected and corrected over <NUM> seconds` |

## is_retry_timeout (rule `retry_timeout`): 14 templates, 10,059 lines

| event_id | lines | level | template |
| --- | --- | --- | --- |
| 223 | 4,276 | ERROR | `Ido packet timeout` |
| 275 | 2,670 | INFO | `NFS Mount failed on <*> slept <NUM> seconds, retrying (<NUM>)` |
| 377 | 1,991 | FATAL | `ciod: Error reading message prefix on CioStream socket to <IP>:<NUM>, Connection timed out` |
| 145 | 518 | SEVERE | `While initializing <*> card iDo machine with LP of <*> caught java.io.IOException: Could not contact iDo with ` |
| 157 | 306 | FATAL | `Kill job <NUM> timed out. Block freed.` |
| 235 | 197 | SEVERE | `While initializing service card iDo with LP of <*> caught java.io.IOException: Could not contact iDo with <*> ` |
| 97 | 47 | FATAL | `memory manager refresh counter timeout...........<NUM>` |
| 162 | 21 | WARNING | `Problem communicating with <*> <*> iDo machine with LP of <*> caught java.lang.IllegalStateException: while ex` |
| 224 | 14 | FATAL | `MailboxMonitor::serviceMailboxes() lib_ido_error: <NUM> BGLERR_IDO_PKT_TIMEOUT connection lost to node/link/se` |
| 163 | 10 | WARNING | `While initializing node card, ido with LP of <*> caught java.lang.IllegalStateException: while executing <*> O` |
| 192 | 4 | SEVERE | `Problem reading the ethernet arl entries fro the service card: java.lang.IllegalStateException: while executin` |
| 381 | 2 | FATAL | `idoproxy communication failure: BGLERR_IDO_PKT_TIMEOUT connection lost to node/link/service card` |
| 250 | 2 | WARNING | `Problem communicating with service card, ido chip: <HEX>:<HEX>:<HEX>:<HEX>:<HEX>:<HEX>. java.lang.IllegalState` |
| 290 | 1 | FATAL | `ddr: redundant bit steering failed, sequencer timeout` |

## is_restart (rule `restart`): 15 templates, 4,283 lines

| event_id | lines | level | template |
| --- | --- | --- | --- |
| 114 | 2,316 | WARNING | `PrepareForService shutting down <*> mCardSernum(<HEX>), <*> mIp(<IP>), mType(<NUM>)) as part of Service Action` |
| 352 | 715 | WARNING | `PrepareForService shutting down <*> card(mLctn(<NODE>), mCardSernum(<HEX>), <*> mIp(<IP>), mType(<NUM>)) as pa` |
| 115 | 537 | WARNING | `EndServiceAction is restarting the <*> in midplane <NODE> as part of Service Action <NUM>` |
| 15 | 129 | INFO | `ciodb has been restarted.` |
| 14 | 114 | INFO | `idoproxydb has been started: $Name: <*> $ Input parameters: -enableflush -loguserinfo db.properties BlueGene1` |
| 180 | 99 | INFO | `shutdown complete` |
| 273 | 72 | INFO | `mmcs_db_server has been started: ./mmcs_db_server --useDatabase BGL --dbproperties <*> --iolog /bgl/BlueLight/` |
| 124 | 71 | INFO | `Starting SystemController` |
| 16 | 63 | INFO | `mmcs_db_server has been started: <*> --useDatabase BGL --dbproperties <*> --iolog /bgl/BlueLight/logs/BGL --re` |
| 237 | 59 | INFO | `BGLMaster has been started: ./BGLMaster --consoleip <IP> --consoleport <NUM> --configfile bglmaster.init --aut` |
| 356 | 51 | WARNING | `EndServiceAction is restarting the <*> cards in Midplane <NODE> as part of Service Action <NUM>` |
| 302 | 31 | INFO | `BGLMaster has been started: ./BGLMaster --consoleip <IP> --consoleport <NUM> --configfile bglmaster.init --aut` |
| 380 | 18 | INFO | `mmcs_db_server has been started: ./mmcs_db_server --useDatabase BGL --dbproperties db.properties --iolog /bgl/` |
| 142 | 6 | INFO | `BGLMaster has been started: ./BGLMaster --consoleip <IP> --consoleport <NUM> --configfile bglmaster.init` |
| 278 | 2 | INFO | `mmcs_db_server has been started: ./mmcs_db_server --useDatabase BGL --dbproperties serverdb.properties --iolog` |
