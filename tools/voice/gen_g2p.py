#!/usr/bin/env python3
"""Generate Noema's G2P dictionary blob (and user/g2p.h) for v1.7 TTS.

Source dictionary: CMUdict (cmusphinx, BSD-style licence -- see
docs/VOICE_TTS.md), ARPAbet with stress digits, ~126k entries, 3.5 MB
text in the v1.7 prep tree.  Shipping all of it would blow the cell
budget, so this tool prunes to the ~7.6k most common words using the
embedded frequency list below, then force-includes:
  * every word in models/corpus.txt (in-tree corpus),
  * a domain vocabulary (OS/UI/assistant words the voice will say),
  * custom pronunciations CMUdict cannot know (Noema, Sush, ...).
Output is a compact binary blob (~140 KiB) that the voice cell maps
from a pack/disk extent -- it is deliberately NOT compiled into the
cell code (256 KiB cap).  user/g2p.h is code-only and reads the blob
through a caller-provided pointer; this script also (re)generates
g2p.h from the C template embedded at the bottom, so the header and
the blob format cannot drift apart.  Edit the template here.

Embedded frequency list provenance: whole-word entries of the BERT
WordPiece vocabulary (bge-small-en-v1.5 vocab.txt, MIT; vocabulary
order is frequency-ordered from Wikipedia/BookCorpus) intersected
with CMUdict, frozen into this file so regeneration needs no
external data.  It is a ranking proxy, not a corpus study; the
domain/corpus force-includes cover Noema's own vocabulary, and
g2p.h has morphological + letter-rule fallbacks for the rest.

Usage:
  python3 tools/voice/gen_g2p.py [--cmudict PATH] [--count N]
      [--out-blob PATH] [--out-header PATH] [--no-header]
Defaults: cmudict from ~/workspace/noema-v16-prep/g2p/cmudict.dict
(prep tree, not in git -- pass --cmudict for a downloaded copy),
blob to ~/workspace/noema-voice-packs/g2p.dict.bin (pack staging,
weights/dicts stay out of git like other packs), header to
user/g2p.h in this repo.
"""
import argparse, os, re, struct, sys

PHONEMES = ["SIL","AA","AE","AH","AO","AW","AY","EH","ER","EY","IH",
            "IY","OW","OY","UH","UW","B","CH","D","DH","F","G","HH",
            "JH","K","L","M","N","NG","P","R","S","SH","T","TH","V",
            "W","Y","Z","ZH"]
PH_ID = {p: i for i, p in enumerate(PHONEMES)}

# Pronunciations CMUdict cannot know / heteronym defaults.
# Values are ARPAbet with stress digits, same format as CMUdict.
CUSTOM = {
    "noema": "N OW1 M AH0", "sush": "S UH1 SH",
    "kathmandu": "K AE2 T M AA1 N D UW0",
    "nepal": "N IH0 P AO1 L", "nepali": "N IH0 P AA1 L IY0",
    "ai": "EY2 AY1", "os": "OW2 EH1 S", "ui": "Y UW2 AY1",
    "cpu": "S IY2 P IY2 Y UW1", "gpu": "JH IY2 P IY2 Y UW1",
    "usb": "Y UW2 EH2 S B IY1", "wifi": "W AY1 F AY2",
    "wi-fi": "W AY1 F AY2", "url": "Y UW2 AA2 R EH1 L",
    "html": "EY2 CH T IY2 EH2 M EH1 L",
    "read": "R IY1 D",          # heteronym default (present tense)
    "live": "L IH1 V", "close": "K L OW1 Z",
    "minute": "M IH1 N AH0 T", "record": "R EH1 K ER0 D",
    "present": "P R EH1 Z AH0 N T",
    "muse": "M Y UW1 Z", "nexus": "N EH1 K S AH0 S",
    "linux": "L IH1 N AH0 K S", "macos": "M AE1 K OW2 EH1 S",
    "windows": "W IH1 N D OW0 Z", "android": "AE1 N D R OY2 D",
    "github": "G IH1 T HH AH2 B", "qemu": "K Y UW1 EH1 M Y UW0",
    "wasm": "W AA1 Z AH0 M", "ok": "OW1 K EY1",
    "okay": "OW1 K EY1", "hello": "HH AH0 L OW1",
    "microphone": "M AY1 K R AH0 F OW2 N",
    "himalaya": "HH IH2 M AH0 L EY1 AH0",
    "himalayas": "HH IH2 M AH0 L EY1 AH0 Z",
    "everest": "EH1 V ER0 AH0 S T",
    "checksum": "CH EH1 K S AH2 M", "renderer": "R EH1 N D ER0 ER0",
    "unmute": "AH2 N M Y UW1 T", "untrusted": "AH2 N T R AH1 S T IH0 D",
    "earbuds": "IH1 R B AH2 D Z", "offline": "AO1 F L AY1 N",
    "pokhara": "P OW1 K HH AA0 R AA0",
    "rupee": "R UW0 P IY1", "rupees": "R UW0 P IY1 Z",
}

# Domain vocabulary: words the assistant voice will actually say.
# Force-included if CMUdict has them (custom table wins otherwise).
DOMAIN = """
browser search microphone speaker volume battery charging download
upload file files folder document documents settings screen keyboard
mouse window windows desktop launcher terminal editor calculator
calendar clock weather message messages email notification
notifications reminder reminders alarm timer password permission
permissions capability capabilities approval approve approved denied
revoke granted access privacy offline online network wifi internet
connection connected disconnected bluetooth update updates install
installed uninstall restart shutdown sleep wake lock unlock login
logout account user users system kernel cell cells object objects
model models loaded loading ready complete completed failed error
warning confirm cancel delete deleted save saved open opened close
closed start started stop stopped pause paused resume play playing
music song video photo photos image images camera record recording
voice listen listening speak speaking heard understand question
answer answers help please thank thanks sorry welcome morning
afternoon evening night today tomorrow yesterday schedule meeting
minutes seconds hours percent degree degrees celsius fahrenheit
nepal nepali kathmandu english language translate translation
intention intentions agent assistant ring capability
journal audit grant grants expire expired checksum persist disk
memory storage processor display brightness theme themes icon icons
application applications program programs process processes thread
service services pack packs catalogue catalog version release build
test tests passed failure success warning critical security secure
private public share shared sharing sync backup restore factory
reset configure configuration preference preferences default custom
enable enabled disable disabled allow allowed block blocked mute
muted unmute louder quieter brighter darker faster slower bigger
smaller search searching found result results page pages tab tabs
link links website websites bookmark bookmarks history private
cookie cookies javascript rendering renderer sandbox isolated
isolation boundary boundaries trusted untrusted verified signature
signed unsigned key keys token tokens session sessions device
devices phone phones tablet laptop computer computers printer
headphones headset earbuds charger cable cables adapter port ports
""".split()

# Embedded frequency ranking (see provenance note above).
FREQ = """a i the of and in to was he is as for on with that it his by at from her she you had an were but be
this are not my they one which or have him me first all also their has up who out been when after
there into new two its time would no what about said we over then other so more can if like back
them only some could where just during before do made school through than now years most world may
between down well three year while will later city under around did such being used state people
part know against your many second university both national these don known off way until re how
even get head team american because de born united film since still long work south us became any
high again day family see right man eyes house season war states including took life north same each
called name much place however go four group another found won area here going away series left home
music best make hand number company several never last john very album take end good too following
released game played little began district old want those side held own early county league use west
face think government march came small general town june line based something september thought
looked along international air july club went january october our august april york few east show
member college father public come men five set station church next former november room party
located december age got system let love though every look song water century without body black
night within great women single ve building large population river named band white started once
should service top built british open death king moved local times children february book why door
need president order final road although due major died village third knew asked turned st wanted
say together received main son served different behind himself felt members power football law voice
play near park history having saw mother army point front help english street art late hands games
award young put published country division across told often ever french london center six red led
days include light find tell among species really according central half form original gave office
making enough lost full opened must included live given german player run business woman community
cup might million land court development short round seen class story always become sure research
almost director council la career things using island car close force better free support control
field students education married nothing worked others record big inside level anything continued
give james military established non returned feel does title written thing feet william far co
association hard already championship human western department hall role various production heart
living fire version television royal produced working act case society region present radio period
looking least total keep england wife program per brother mind special am works soon political
george services taken created further able reached david union joined upon done important social
information either appeared position ground lead rock dark election board france hair course arms
site police girl instead real sound words moment someone summer project announced san less wrote
past followed blue founded al finally india taking records america design considered northern god
stop battle toward european outside described track today playing language call heard professional
low australia miles california win yet green trying blood southern science maybe everything match
square mouth video race recorded leave above daughter points space museum change middle common move
tv post lake seven tried elected closed ten paul minister months start chief return canada person
sea release similar modern brought rest hit formed mr floor event doing thomas robert care killed
training star week needed turn finished railway rather news health sent example ran term michael
coming currently yes forces despite gold areas stage fact dead says popular originally germany
probably developed result pulled friend stood money running mi signed word songs child eventually
met tour average teams minutes festival current deep kind decided usually eastern seemed episode bed
added table indian private charles route available idea throughout centre addition appointed style
books eight construction press mean wall friends remained schools study institute oh chinese
sometimes events possible australian type brown forward talk process food debut seat performance
committee features character arts herself else lot strong russian range hours peter arm morning dr
sold quickly directed guitar china list performed media uk players smile myself placed coach
province towards leading whole boy official designed grand census europe attack japanese henry cross
getting alone action lower network wide washington japan hospital believe changed sister hold gone
sir ship studies academy shot rights below base bad involved kept largest bank future especially
beginning mark movement section female magazine plan professor lord longer sat walked hill actually
civil energy model families size thus aircraft completed includes data captain fight vocals featured
richard bridge fourth officer stone hear means medical groups management self lips competition
entire lived technology leaving federal tournament bit passed hot independent awards kingdom mary
spent fine reported jack fall raised itself stay true studio sports replaced paris systems saint
leader theatre whose market capital parents spanish canadian earth cut degree writing bay christian
awarded natural higher bill coast provided previous senior valley organization stopped onto
countries parts conference queen security interest saying allowed master earlier phone matter smith
winning try happened moving campaign los breath nearly mid certain girls date italian african
standing fell artist shows deal mine industry everyone republic provide collection library student
primary owned older via heavy makes attention anyone africa stated length ended fingers command
staff skin foreign opening governor okay medal kill sun cover job introduced chest hell feeling
success meet reason standard meeting novel trade source buildings rose guy goal chapter native
husband previously unit limited entered weeks producer operations mountain takes covered forced
related roman complete successful key texas cold channel traditional films dance clear approximately
nine van prince question active tracks ireland regional silver author personal sense operation
economic holding twenty isbn additional speed hour edition regular historic places whom shook movie
secretary prior report chicago read foundation view engine scored units ask airport property ready
immediately lady month listed contract manager themselves lines navy writer meant runs practice
championships singer glass commission required forest starting culture generally giving access
attended test couple stand catholic martin caught executive eye thinking chair quite shoulder hope
decision plays defeated municipality whether structure offered slowly pain ice direction paper
mission mostly noted individual managed nature lives plant helped except studied computer figure
relationship issue significant loss die smiled gun ago highest male bring goals mexico problem
distance commercial completely location annual famous drive neck surface caused italy understand
greek highway wrong hotel comes appearance joseph double issues musical companies castle income
review assembly bass initially parliament artists experience particular walk foot engineering
talking window dropped miss baby boys break stars edge remember policy carried train stadium bar sex
angeles evidence becoming assistant soviet upper step wing youth financial reach actor numerous
nodded arrived minute believed sorry complex beautiful victory associated temple chance perhaps
metal bishop lee launched particularly tree le retired subject prize contains yeah theory empire
suddenly waiting trust recording happy terms camp champion religious pass zealand names port ancient
tom corner represented watch legal anti justice cause watched brothers material changes simply
response louis fast answer historical stories straight create feature increased rate administration
virginia el activities cultural overall winner programs basketball legs guard beyond cast doctor mm
flight results remains cost effect winter larger islands problems chairman grew commander pay failed
selected hurt fort box regiment majority journal edward plans shown pretty irish characters directly
scene likely operated allow spring junior matches looks mike houses fellow beach marriage rules oil
florida expected nearby congress sam peace recent wait subsequently cell variety serving agreed
please poor joe pacific attempt wood democratic piece prime rural mile touch appears township
soldiers pennsylvania closer fighting claimed score jones physical editor filled genus specific
sitting super mom therefore supported status fear cases store meaning wales minor spain tower focus
vice frank follow parish separate golden horse fifth remaining branch presented stared uses secret
forms baseball exactly choice note discovered travel composed truth russia ball color kiss dad wind
continue ring referred numbers digital greater metres slightly direct increase responsible crew rule
trees troops broke goes individuals hundred weight creek sleep memory defense provides ordered code
value jewish windows safe judge whatever corps realized growing pre cities alexander gaze lies
spread scott letter showed situation mayor transport watching workers extended expression normal
chart multiple border host daily mrs walls piano heat cannot earned products drama era authority
seasons join grade sign difficult machine territory mainly stations squadron stepped iron serve
appear sky speak broken charge knowledge kilometres removed ships article campus simple pushed
britain leaves recently cd soft boston latter easy acquired poland quality officers presence planned
nations mass broadcast jean share image influence wild offer emperor electric reading headed ability
promoted yellow ministry throat smaller politician latin spoke cars williams males lack pop acting
seeing consists estate pressure johnson newspaper jr chris olympics online conditions beat elements
walking vote needs carolina text featuring global block shirt levels francisco purpose females et
dutch duke ahead gas twice safety serious turning highly lieutenant firm maria amount mixed daniel
proposed perfect agreement affairs seconds contemporary paid prison save kitchen label
administrative intended constructed academic nice teacher races formerly corporation ben nation
issued shut drums housing victoria seems opera graduated function von mentioned picked build
recognized shortly protection picture notable exchange elections loved percent racing fish elizabeth
garden volume hockey beside settled competed replied drew actress marine scotland steel glanced farm
steve risk tonight positive magic singles effects gray screen dog residents bus sides none secondary
literature polish destroyed flying founder households lay reserve usa gallery industrial younger
approach appearances urban ones finish avenue powerful fully growth page honor jersey projects
advanced revealed basic infantry pair equipment visit evening search grant effort solo treatment
buried republican primarily bottom owner israel gives jim dream bob remain spot notes produce
champions contact ed soul accepted ways del losing split price capacity basis trial questions guess
officially memorial naval initial whispered median engineer sydney columbia strength tears senate
card asian agent software draw warm supposed com pro transferred leaned candidate escape mountains
asia potential activity entertainment seem traffic jackson murder slow product orchestra haven
agency bbc taught website comedy unable storm planning albums rugby environment scientific grabbed
protect boat typically damage principal divided dedicated mount ohio pick fought driver empty
shoulders sort thank berlin prominent account freedom necessary efforts alex headquarters follows
alongside des simon andrew suggested operating learning steps sweet technical begin easily teeth
speaking settlement scale renamed ray max enemy semi joint compared scottish leadership analysis
offers georgia pieces captured animal deputy guest organized tony combined method challenge huge
wants battalion sons rise crime types facilities telling path platform sit tells assigned rich pull
commonly alive letters concept conducted wearing happen bought becomes holy gets ocean defeat
languages purchased coffee occurred titled declared applied sciences concert sounds jazz brain
painting fleet tax nick michigan count animals leaders episodes content birth clubs palace critical
refused fair leg laughed returning surrounding participated formation lifted pointed connected rome
medicine laid taylor santa powers adam tall shared focused knowing yards entrance falls calling
sources chosen beneath resources yard nominated silence zone defined gained thirty bodies moon
adopted christmas widely register apart iran premier serves du unknown parties generation continues
quick fields brigade quiet teaching clothes impact weapons partner flat theater supreme relations
plants suffered wilson kids begins seats armed internet models worth laws communities classes
background knows thanks quarter reaching humans carry killing format kong hong setting architecture
disease railroad inc possibly wish arthur thoughts harry doors density crowd illinois stomach tone
unique reports anyway liberal der vehicle thick dry drug faced largely facility theme holds creation
strange colonel revolution bell politics turns silent rail relief independence combat shape write
determined sales learned finger oxford providing heritage fiction situated designated allowing
distribution hosted sight interview estimated reduced toronto keeping guys damn claim motion sport
sixth stayed en rear receive handed twelve dress audience granted brazil spirit noticed etc olympic
representative eric tight trouble reviews drink vampire missing roles ranked newly household finals
wave critics phase massachusetts pilot unlike philadelphia bright guns crown organizations roof
respectively clearly tongue marked circle fox korea bronze brian expanded sexual supply yourself
inspired labour reference vision draft connection brand reasons classic driving trip jesus cells
entry neither trail claims atlantic orders labor nose afraid identified intelligence calls cancer
attacked passing stephen positions imperial grey jason sunday swedish avoid extra uncle message
covers allows surprise materials fame hunter citizens figures davis environmental confirmed shit
titles di performing difference acts attacks existing votes opportunity nor shop entirely trains
opposite pakistan develop resulted representatives actions reality pressed barely wine conversation
faculty northwest ends documentary nuclear stock grace sets eat alternative bag resulting creating
surprised cemetery drop finding sarah cricket streets tradition ride exhibition target ear explained
rain composer injury apartment municipal educational occupied netherlands clean billion constitution
learn maximum classical francis lose opposition jose ontario bear core hills rolled ending drawn
permanent fun lewis sites chamber ryan scoring height lyrics staring officials snow oldest orange
qualified interior apparently succeeded thousand dinner lights existence fans heavily greatest
conservative send bowl plus enter catch economy duty speech authorities princess performances
versions shall graduate pictures effective remembered poetry desk crossed starring starts passenger
sharp acres ass weather falling rank fund supporting check adult publishing heads southeast lane
application bc les condition transfer prevent display ex regions earl federation cool relatively
answered besides obtained portion mix reaction liked dean express peak counter religion chain rare
miller convention aid lie vehicles mobile perform squad wonder lying crazy sword attempted centuries
philosophy category anna interested sweden wolf frequently abandoned literary alliance task entitled
threw promotion factory tiny soccer visited matt fm achieved defence internal persian methods
arrested otherwise cambridge programming villages elementary districts rooms criminal conflict worry
trained attempts waited signal bird truck subsequent programme ad communist details faith sector
patrick carrying laugh controlled korean showing origin fuel evil brief identity darkness address
pool missed publication web planet ian anne wings invited briefly standards kissed ideas climate
causing walter worse albert articles winners desire aged northeast dangerous gate doubt wooden multi
poet rising funding communications communication violence copies prepared ford investigation skills
pulling electronic containing ultimately offices singing understanding restaurant tomorrow fashion
christ ward da pope stands flow studios aired commissioned contained exist fresh americans wrestling
approved kid employed respect suit angel asking increasing frame angry selling thin finds
temperature statement ali explain inhabitants towns extensive narrow jane flowers images promise
somewhere object fly closely bureau cape weekly presidential legislative launch founding artillery
strike un institutions roll writers landing chose kevin anymore attorney fit dan billboard receiving
agricultural breaking sought dave admitted lands mexican charlie specifically hole howard credit
moscow roads accident proved wear struck hey guards stuff slid expansion cat anthony melbourne
opposed sub southwest architect failure plane map camera tank listen regarding wet introduction
metropolitan link fighter inch grown gene anger fixed buy dvd khan domestic worldwide chapel mill
functions examples developing turkey hits pocket antonio papers grow unless circuit concerned
attached journalist selection journey converted provincial painted hearing aren bands negative aside
wondered knight lap survey ma noise billy shooting guide bedroom priest resistance motor homes
sounded giant scenes equal comic patients hidden solid actual bringing afternoon touched funds
wedding consisted marie canal sr kim treaty turkish recognition residence cathedral broad knees
incident shaped fired norwegian handle cheek contest represent representing beauty birds advantage
emergency wrapped drawing notice pink broadcasting somehow bachelor seventh collected registered
establishment alan assumed chemical personnel roger retirement jeff portuguese wore tied device
threat progress advance banks hired manchester nfl teachers structures forever tennis helping
saturday sale applications junction hip incorporated neighborhood dressed ceremony influenced hers
visual stairs decades inner kansas hung hoped gain scheduled downtown engaged austria clock norway
certainly pale protected victor employees plate putting surrounded finishing blues tropical
minnesota consider philippines accept retrieved concern anderson properties institution gordon
successfully vietnam backing outstanding muslim crossing folk producing usual demand occurs observed
lawyer educated kelly string pleasure budget items quietly colorado philip typical derived survived
asks mental jake jews distinguished ltd sri extremely athletic loud thousands worried shadow
transportation horses weapon arena importance users tim objects contributed dragon douglas aware
senator johnny jordan sisters engines flag investment samuel shock capable clark row wheel refers
session familiar biggest wins hate maintained drove hamilton request expressed injured underground
churches walker wars tunnel passes stupid agriculture softly cabinet regarded joining indiana push
dates spend behavior woods protein gently chase morgan mention burning wake combination occur mirror
leads jimmy indeed impossible singapore paintings covering soldier locations attendance sell
historian wisconsin invasion argued painter diego changing egypt experienced inches missouri grounds
spoken switzerland reform rolling ha forget massive resigned burned allen tennessee locked values
improved wounded universe sick dating facing pack purchase user moments merged anniversary coal
brick understood causes dynasty queensland establish stores crisis promote hoping views cards
referee extension raise arizona improve colonial formal charged palm lucky hide rescue faces
feelings candidates juan goods courses weekend luke cash fallen delivered affected installed
carefully tries swiss hollywood costs lincoln responsibility shore file proper normally maryland
assistance jump constant offering friendly waters persons realize contain trophy partnership factor
musicians cry bound oregon indicated hero houston medium consisting somewhat cycle beer moore
frederick gotten eleven worst weak approached arranged chin loan universal bond fifteen pattern
disappeared translated lip arab capture interests insurance shifted cave prix warning sections
courts coat plot smell feed golf favorite maintain knife vs voted degrees finance quebec opinion
translation manner ruled operate productions choose musician discovery confused tired separated
stream techniques committed attend ranking kings throw passengers measure horror fan mining sand
danger salt calm decade dam require runner rush associate greece rivers consecutive matthew sighed
documents steam edited closing tie accused islamic distributed directors organisation bruce
breathing mad lit arrival concrete taste composition shaking faster amateur adjacent stating twin
flew tokyo publications obviously ridge storage carl pages concluded desert driven universities ages
terminal sequence borough constituency creative cousin economics dreams margaret notably reduce
montreal mode ears saved jan vocal andy riding roughly threatened meters meanwhile landed compete
repeated grass czech regularly charges tea sudden appeal solution describes pierre classification
glad parking belt physics rachel add hungarian participate expedition damaged gift childhood fifty
mathematics jumped letting defensive mph testing hundreds shoot owners matters smoke israeli
kentucky dancing mounted grandfather emma designs profit argentina truly li lawrence cole begun
detroit willing branches smiling decide miami enjoyed recordings poverty ethnic gay gary arabic
accompanied fishing determine residential acid alice returns starred mail jonathan strategy net
forty cook businesses equivalent commonwealth distinct ill seriously shift harris replace rio
imagine formula ensure additionally scheme conservation occasionally purposes feels favor contrast
hanging hunt movies instruments victims danish christopher busy demon sugar earliest colony studying
balance duties belgium slipped carter visible stages iraq fifa commune forming zero continuing
talked counties legend bathroom option tail clay daughters afterwards severe jaw visitors devices
aviation russell kate entering subjects temporary swimming forth smooth ghost audio bush operates
rocks movements signs eddie ann voices honorary memories dallas pure measures racial promised
harvard ceo parliamentary indicate benefit flesh dublin louisiana patient sleeping membership
coastal medieval wanting element scholars rice limit survive makeup rating definitely collaboration
obvious boss ms baron birthday linked soil diocese offensive shell waist plain ross organ resolution
manufacturing adding relative kennedy whilst moth marketing gardens crash heading partners credited
carlos moves cable marshall depending bottle represents rejected responded existed jobs denmark lock
treated graham routes talent commissioner drugs secure tests reign restored photography
contributions oklahoma designer disc grin seattle robin paused atlanta unusual praised las laughing
satellite hungary visiting interesting factors deck poems norman stuck speaker rifle domain
premiered dc comics actors reputation eliminated ceiling prisoners script leather austin mississippi
rapidly admiral parallel charlotte guilty tools gender divisions fruit laboratory nelson fantasy
marry rapid aunt tribe requirements aspects suicide amongst adams bone ukraine abc kick sees
edinburgh clothing column rough gods hunting broadway gathered concerns spending ty snapped requires
solar bones cavalry iowa drinking waste index franklin charity thompson stewart tip flash landscape
friday enjoy singh poem listening eighth fred differences adapted bomb ukrainian surgery corporate
masters anywhere waves odd sean portugal orleans dick debate kent eating puerto cleared expect
cinema guitarist blocks electrical agree involving depth dying panel struggle peninsula adults
novels emerged vienna metro debuted shoes tamil songwriter meets prove beating instance heaven
scared sending marks artistic passage superior significantly shopping retained malaysia technique
cheeks warren maintenance destroy extreme allied appearing fill advice alabama qualifying policies
cleveland hat battery smart authors soundtrack acted dated lb glance equipped coalition funny outer
ambassador roy possibility couples campbell dna loose ethan supplies gonna monster shake agents
frequency springs dogs practices gang plastic easier suggests gulf blade exposed colors industries
markets pan nervous electoral charts legislation ownership mac appointment shield copy assault
socialist abbey monument license throne employment jay replacement charter cloud powered suffering
accounts oak connecticut strongly wright colour crystal context welsh networks voiced gabriel jerry
forehead manage schedule totally forests occupation print nicholas brazilian strategic vampires
engineers roots seek correct instrumental und alfred backed hop stanley robinson traveled wayne
welcome austrian achieve exit rates strip whereas sing deeply adventure bobby rick jamie careful
components cap useful personality knee pushing hosts protest ca ottoman symphony boundary processes
considering considerable tons cooper trading dear conduct illegal apple revolutionary holiday
definition harder jacob circumstances destruction popularity grip classified liverpool donald
baltimore flows seeking honour approval mechanical till happening statue critic increasingly
immediate describe commerce stare indonesia meat rounds boats baker orthodox depression formally
worn naked claire muttered sentence emily document criticism wished vessel spiritual bent virgin
parker minimum murray lunch danny printed compilation keyboards false blow belonged raising cutting
pittsburgh shadows hated indigenous jon barry scholar ah oliver stick susan meetings attracted spell
romantic ye photo demanded customers logan revival keys modified commanded jeans upset raw phil
detective hiding resident vincent experiences diamond defeating coverage lucas external parks
franchise helen bible successor percussion celebrated il lift profile clan romania mills nobody
achievement shrugged fault rhythm initiative breakfast carbon lasted violent wound ken killer
gradually filmed dollars processing remove criticized guests sang chemistry legislature disney
uniform escaped integrated proposal purple denied liquid karl influential morris nights stones
intense experimental twisted pace nazi mitchell blind reporter newspapers centers burn basin
forgotten surviving filed collections monastery losses manual couch description appropriate merely
tag missions sebastian restoration replacing triple elder julia warriors benjamin julian convinced
stronger amazing declined versus merchant happens output finland bare barbara absence ignored dawn
injuries producers luis admit expensive electricity nba exception symbol ladies shower sheriff
characteristics aimed button ratio effectively summit angle jury bears foster vessels pants executed
evans dozen advertising kicked patrol competitions lifetime principles athletics birmingham
sponsored rob nomination acoustic creature longest credits harbor dust josh territories milk
infrastructure completion thailand indians leon archbishop assist pitch blake arrangement girlfriend
serbian operational hence sad scent fur dj sessions hp refer rarely exists scientists dirty penalty
burst portrait seed pole limits rival stable alpha grave constitutional alcohol arrest flower
mystery devil architectural relationships greatly habitat larry progressive remote cotton preserved
reaches cited vast scholarship decisions cbs joy teach editions knocked eve searching partly
participation gap animated fate excellent na alternate saints youngest climbed suggest discussion
staying choir lakes jacket revenue nevertheless peaked instrument wondering annually managing neil
signing terry apply clinical brooklyn aim catherine fuck farmers figured ninth pride hugh evolution
ordinary involvement comfortable shouted tech encouraged taiwan representation sharing panic exact
cargo competing fat cried occasions pa cabin borders utah marcus badly muscles victorian transition
warner bet permission slave terrible similarly shares seth possession medals benefits colleges
lowered perfectly mall transit publisher harrison deaths elevation asleep machines sigh ash hardly
argument occasion parent leo decline contribution concentration opportunities hispanic guardian
extent emotions hips mason volumes bloody controversy diameter steady mistake phoenix identify
violin departure richmond spin funeral enemies gear literally connor random sergeant grab confusion
transmission informed op leaning sacred suspended thinks gates portland luck agencies yours hull
expert muscle layer practical sculpture jerusalem latest lloyd statistics deeper recommended warrior
arkansas mess supports greg eagle recovered rated concerts rushed stops eggs files premiere keith
delhi turner pit affair belief paint mate victim withdrew bonus styles fled glasgow technologies
funded nbc adaptation portrayed cooperation supporters judges bernard justin hallway ralph
graduating controversial distant continental spider bite recognize intention mixing egyptian bow
tourism suppose claiming tiger dominated participants vi nurse partially tape psychology essential
touring duo voting civilian emotional channels apparent hebrew tommy carrier intersection beast
hudson lab nova bench discuss costa detailed behalf drivers unfortunately obtain rocky siege
friendship honey amy hang posted governments collins respond wildlife preferred operator laura
pregnant videos dennis suspected boots instantly weird automatic businessman alleged placing
throwing ph mood perry venue jet remainder passion biological boyfriend dirt buffalo ron segment
abuse genre thrown stroke colored stress exercise displayed struggled abroad dramatic wonderful
thereafter madrid component widespread tale citizen todd monday vancouver overseas forcing crying
descent discussed substantial ranks regime provinces switch drum zane ted tribes proof lp cream
researchers volunteer manor silk milan donated allies venture principle delivery enterprise bars
traditionally witch reminded copper pete inter links colin grinned elsewhere competitive frequent
scream tension texts submarine finnish defending defend pat detail affiliated stuart themes villa
periods tool belgian ruling crimes answers folded licensed resort demolished hans lucy lion traded
photographs writes craig trials generated beth noble debt percentage yorkshire erected ss viewed
grades confidence ceased islam telephone retail chile roberts sixteen commented hampshire innocent
dual pounds checked regulations afghanistan sung rico liberty assets bigger options angels relegated
tribute wells attending leaf butler romanian forum monthly lisa patterns madison hurricane rev
bristol elite valuable disaster democracy awareness germans loop absolutely paying populations maine
sole prayer spencer releases doorway bull lover midnight conclusion thirteen lily mediterranean
proud sample drummer guinea murphy climb instant attributed horn railways steven autumn ferry
opponent root traveling secured corridor stretched tales sheet trinity cattle helps indicates
manhattan murdered fitted gentle grandmother mines shocked vegas produces caribbean belong
continuous desperate drunk historically trio waved raf dealing nathan bat murmured interrupted
residing scientist pioneer harold aaron delta attempting minority mini believes chorus tend lots
eyed indoor load shots updated jail concerning connecting wealth slaves arrive rangers sufficient
rebuilt cardinal flood muhammad whenever relation runners moral repair viewers arriving revenge punk
assisted bath fairly breathe lists innings illustrated whisper nearest voters clinton ties ultimate
screamed beijing lions andre fictional gathering comfort radar suitable dismissed ban pine wrist
atmosphere bid timber giants cameron recovery uss identical categories switched serbia laughter noah
ensemble therapy peoples touching locally pearl platforms everywhere ballet tables lanka herbert
outdoor toured derek spaces contested swept exclusive slight connections winds prisoner collective
bangladesh tube publicly wealthy thai isolated select insisted pen fortune ticket spotted reportedly
animation enforcement tanks decides wider lowest owen nod hitting gregory furthermore magazines
fighters solutions pointing requested peru reed chancellor knights mask worker eldest flames
reduction volunteers reporting wire advisory endemic origins settlers pursue knock consumer eu
compound creatures mansion sentenced ivan deployed guitars frowned involves mechanism kilometers
perspective shops maps terminus duncan alien fist bridges heroes fed derby swallowed patent sara
illness characterized adventures slide hawaii jurisdiction adelaide walks biology se rogers swing
tightly boundaries prepare implementation stolen certified colombia edwards garage recalled rage
harm nigeria breast furniture pupils settle cuba balls client alaska linear thrust celebration
latino genetic terror lightning fee witness lodge establishing skull earning hood rebellion wang
sporting warned missile devoted activist porch worship fourteen package decorated housed chess
sailed doctors oscar joan treat garcia harbour jeremy traditions dominant jacques relocated
amendment sized companion simultaneously volleyball spun acre increases stopping loves belongs
affect drafted tossed scout battles filming shoved munich tenure vertical romance pc argue craft
ranging opens honest tyler yesterday virtual muslims reveal snake immigrants radical screaming
speakers firing saving belonging ease lighting prefecture blame farmer hungry grows rubbed beam sur
subsidiary armenian sao dropping conventional microsoft reply qualify spots sweat festivals
immigration physician discover exposure sandy explanation isaac implemented hart initiated connect
stakes presents heights householder pleased tourist regardless slip closest surely sultan brings
riley preparation aboard slammed baptist experiment ongoing interstate organic playoffs hindu error
tours tier plenty arrangements talks trapped excited sank ho athens denver welfare suburb athletes
trick diverse belly exclusively yelled conversion internationally computers conductor abilities
sensitive hello dispute measured globe rocket prices amsterdam flights tigers inn municipalities
emotion references explains airlines manufactured pm archaeological interpretation devon comment
settlements kissing absolute improvement suite impressed barcelona sullivan jefferson towers jesse
julie grandson hi gauge regard rings interviews trace raymond thumb departments burns serial
bulgarian scores demonstrated kyle alberta underneath relieved acquisition phrase cliff reveals han
cuts merger custom nee gilbert graduation assessment cafe difficulty demands swung democrat jennifer
commons grove completing focuses sum substitute bearing stretch reception reflected essentially
destination pairs survival resource promoting doubles messages tear parade florence harvey incumbent
partial framework pedro frozen procedure olivia controls shelter personally temperatures brisbane
tested sits marble comprehensive oxygen leonard inaugural iranian referring quarters attitude
mainstream lined mars dakota norfolk unsuccessful explosion helicopter congressional inspector bitch
seal departed divine coaching examination punishment manufacturer sink columns unincorporated
signals nevada squeezed dylan dining photos martial manuel eighteen elevator brushed plates
ministers ivy congregation slept specialized taxes curve restricted negotiations likes statistical
arnold inspiration execution bold intermediate significance margin ruler wheels gothic intellectual
dependent listened eligible buses widow syria earn cincinnati collapsed recipient secrets accessible
philippine maritime goddess clerk surrender breaks playoff database ideal beetle aspect soap
regulation strings expand anglo shorter crosses retreat tough coins wallace directions pressing
shipping locomotives comparison topics nephew distinction honors travelled sierra ibn fortress sa
recognised carved clients intent coaches describing bread beaten northwestern merit youtube collapse
challenges em historians objective submitted virus attacking drake assume diseases marc stem leeds
farming glasses visits nowhere fellowship relevant carries restaurants experiments constantly bases
targets shah tenth opponents verse territorial writings corruption instruction inherited reverse
emphasis employee arch keeps rabbi watson payment uh nancy venice fastest sexy banned adrian
properly ruth touchdown dollar boards metre circles edges favour comments ok travels liberation
scattered firmly holland permitted diesel kenya den originated demons resumed dragged rider servant
blinked extend torn input meal everybody cylinder kinds camps bullet logic croatian evolved healthy
fool chocolate wise preserve pradesh respective chicken artificial gross corresponding convicted
cage caroline dialogue narrative stranger mario christianity failing trent commanding buddhist
maurice focusing yale bike altitude mouse revised veteran pulls theology crashed campaigns legion
drag excellence customer cancelled intensity excuse participating contributing printing variable
curious bin legacy renaissance symptoms binding vocalist dancer grammar gospel democrats ya enters
diplomatic hitler clouds mathematical quit defended oriented fundamental hardware impressive equally
convince confederate guilt chuck sliding magnetic narrowed petersburg bulgaria otto phd skill reader
hopes pitcher reservoir hearts automatically expecting mysterious bennett extensively imagined seeds
monitor fix journalism struggling signature ranch encounter photographer observation protests
influences calendar cruz croatia locomotive hughes naturally shakespeare basement hook faded
theories approaches dare phillips filling fury obama efficient arc deliver min raid breeding
inducted leagues efficiency axis montana eagles supplied instructions karen picking indicating trap
anchor practically christians tomb vary occasional electronics lords readers newcastle faint
innovation collect situations engagement claude mixture peer tissue logo lean floors architects
reducing rope ottawa samples banking declaration proteins resignation francois saudi advocate
exhibited armor twins divorce abraham reviewed jo temporarily matrix physically pulse curled
difficulties bengal usage annie riders certificate holes warsaw distinctive jessica mutual customs
circular eugene removal loaded mere vulnerable depicted generations dame heir enormous lightly
climbing pitched lessons pilots nepal ram google preparing brad louise renowned liam plaza shaw
sophie brilliant bills fucking mainland server pleasant seized veterans jerked fail beta brush
radiation stored warmth southeastern nate sin raced berkeley joke athlete designation trunk roland
qualification archives heels artwork receives judicial reserves woke installation abu floating fake
lesser excitement interface concentrated addressed characteristic amanda saxophone monk auto
releasing egg dies interaction defender ce outbreak glory loving sequel consciousness http awake ski
enrolled handling rookie brow somebody biography warfare amounts contracts presentation fabric
dissolved challenged meter psychological elevated rally accurate hospitals undergraduate specialist
venezuela exhibit shed nursing protestant fluid structural footage jared consistent prey succession
reflect exile lebanon wiped suspect shanghai resting integration preservation marvel variant pirates
sheep rounded capita sailing colonies manuscript deemed variations clarke functional emerging boxing
relaxed curse azerbaijan heavyweight nickname editorial rang grid tightened earthquake flashed
miguel rushing improvements boxes brooks consumption molecular felix societies repeatedly variation
aids civic graphics professionals realm autonomous receiver delayed workshop militia chairs trump
canyon harsh extending lovely happiness stake eyebrows embassy wellington hannah sony corners
bishops swear cloth contents xi namely commenced stanford nashville courage graphic commitment
garrison hamlet clearing rebels attraction literacy cooking ruins temples jenny humanity celebrate
freight sixty rebel bastard newton deer smiles delaware singers approaching assists flame boulevard
barrel planted pursuit consequences posts shallow invitation rode depot ernest kane rod concepts
preston topic chambers striking blast arrives descendants montgomery ranges worlds span chaos praise
fewer sanctuary mud fbi maintaining unity harper bore handsome closure tournaments thunder nebraska
linda facade puts satisfied argentine dale cork dome panama tasks experts feeding equation engage
bryan um quartet melody disbanded sheffield blocked gasped delay kisses maggie connects poured
creator publishers guided ellis extinct hug gaining complicated poll clenched investigate thereby
quantum spine humor kills administered semifinals encountered ignore commentary bother roosevelt
plains halfway flowing cultures crack imprisoned neighboring airline gather wolves marathon
transformed cruise organisations carol punch exhibitions numbered alarm ratings daddy silently
queens colours impression guidance liu tactical marshal della arrow rested feared tender owns bitter
advisor escort spare farms grants dragons encourage colleagues cameras sucked pile spirits prague
statements suspension landmark fence torture recreation bags permanently survivors pond spy
predecessor bombing coup protecting transformation glow dug priests andrea feat barn jumping
casualties stern auckland pipe revealing ba trevor mercy spectrum yang consist governing
collaborated possessed epic comprises blew shane lopez honored magical sacrifice judgment perceived
hammer mtv baronet tune das missionary sheets neutral oral threatening attractive shade aims
seminary estates michel wounds refugees manufacturers mercury syndrome porter hamburg identification
upstairs purse widened pause cared breathed affiliate santiago prevented celtic fisher recruited
byzantine reconstruction farther diet sake au spite sensation blank separation vladimir armies anime
accommodate orbit cult sofia archive founders sustained disorder northeastern mia crops violet
threats blanket fires canton followers southwestern prototype voyage assignment altered moderate
protocol pistol questioned brass lifting math authored doug dimensional dynamic pronounced grateful
quest uncomfortable boom presidency stevens relating politicians chen barrier quinn diana mosque
tribal cheese palmer portions sometime chester treasure wu bend download millions reforms
registration consequently monitoring ate preliminary brandon invented eaten exterior intervention
ports documented log displays lecture sally favourite vermont lo invisible isle breed journalists
relay speaks backward explore actively stefan procedures cannon blond kenneth centered servants
chains libraries malcolm essex henri slavery facts fairy coached cassie cats washed cop announcement
item vinyl activated marco frontier growled curriculum loyal accomplished leslie ritual kenny
napoleon hollow hybrid jungle stationed friedrich counted platinum theatrical seated rubber glen
diversity healing extends id provisions administrator columbus tributary te assured org prestigious
examined lectures grammy ronald associations bailey allan essays flute believing consultant
proceedings travelling kit kerala yugoslavia buddy methodist burial centres batman discontinued bo
dock stockholm lungs severely citing manga steal mumbai iraqi robot celebrity bride broadcasts
abolished pot joel overhead franz packed reconnaissance johann acknowledged introduce handled
doctorate developments drinks alley palestine proceeded recover bradley grain patch afford infection
nationalist legendary interchange virtually gen gravity exploration amber vital wishes powell
doctrine elbow screenplay contribute indonesian pet creates enzyme kylie discipline drops manila
hunger layers suffer fever bits monica keyboard manages searched appeals testament grande reid
beliefs congo si requiring casey regret streak rape depends syrian sprint pound tourists upcoming
pub tense practiced echo nationwide guild motorcycle liz chiefs desired elena bye precious absorbed
relatives booth pianist citizenship exhausted wilhelm noting quarterback urge hectares ace holly
blonde davies parked sustainable stepping twentieth airfield galaxy nest chip tan shaft paulo
requirement paradise tobacco trans renewed vietnamese suggesting catching holmes enjoying md trips
colt holder butterfly nerve reformed cherry bowling trailer carriage goodbye appreciate toy joshua
interactive enabled involve collar determination bunch facebook recall shorts superintendent
episcopal frustration giovanni nineteenth laser privately array circulation armstrong deals painful
permit discrimination aires retiring cottage ni horizon ellen jamaica ripped fernando chapters
playstation patron lecturer navigation behaviour genes georgian export solomon rivals swift
seventeen rodriguez princeton independently sox arguing entity casting hank criteria oakland
geographic milwaukee reflection expanding conquest dubbed halt brave brunswick doi arched curtis
divorced predominantly somerset streams ugly zoo horrible curved buenos fierce dictionary vector
theological unions handful stability chan punjab segments altar ignoring gesture monsters pastor
thighs unexpected operators abruptly coin compiled associates improving migration pin compact
collegiate reserved roster restore assembled hurry oval flags martha victories sharply argues deadly
neo drawings symbols performer griffin restrictions editing andrews java journals arabia
compositions dee pierce removing hindi casino runway civilians minds nasa hotels refuge rent retain
potentially conferences suburban conducting descended massacre ammunition terrain fork souls counts
chelsea durham drives cab perth realizing palestinian finn simpson betty moreover particles
cardinals tent evaluation extraordinary inscription wednesday chloe maintains panels ashley trucks
cluster sunlight strikes zhang dialect canon tucked collecting maker quoted evan franco aria buying
cleaning eva closet provision apollo clinic rat necessarily ac venues flipped cent spreading
trustees checking authorized disappointed notion duration trumpet hesitated topped brussels rolls
theoretical hint define aggressive repeat wash peaceful optical width allegedly mcdonald strict
copyright investors mar jam witnesses sounding miranda michelle privacy hugo harmony valid lynn
glared nina headquartered diving boarding gibson albanian marsh routine dealt enhanced er
intelligent substance targeted enlisted discovers spinning observations pissed smoking rebecca
capitol visa varied costume seemingly indies compensation surgeon thursday arsenal westminster
suburbs rid anglican knots foods alumni lighter fraser whoever portal scandal gavin advised
instructor flooding terrorist teenage interim senses duck teen thesis abby eager overcome newport
glenn rises shame prompted priority forgot bomber nicolas protective cartoon katherine breeze lonely
trusted henderson richardson relax banner candy palms remarkable legends essay ordained edmund
rifles trigger sail alert audiences penn sussex siblings pursued indianapolis resist rosa
consequence succeed avoided inland counsel profession chronicle hurried eyebrow eventual bleeding
innovative cure committees accounting con scope hardy heather tenor gut herald codes tore scales
wagon luxury tin prefer fountain triangle bonds darling convoy dried traced beings troy accidentally
slam findings smelled joey lawyers outcome steep bosnia configuration shifting toll brook performers
lobby philosophical construct shrine aggregate boot cox phenomenon savage insane solely reynolds
lifestyle nationally holdings consideration enable edgar mo mama fights chances atomic hub
conjunction awkward reactions currency finale kumar underwent steering elaborate gifts comprising
melissa veins reasonable sunshine chi solve trails inhabited elimination ethics huh ana molly
consent apartments layout marines hunters bulk hometown cracked reads neighbouring withdrawn
admission wingspan damned anthology lancashire brands batting forgive cuban awful dimensions
imagination dante tracking desperately goalkeeper groaned workshops confident burton gerald milton
circus uncertain slope copenhagen sophia fog philosopher portraits accent cycling varying gripped
larvae garrett specified scotia mature luther kurt rap aerial ferdinand heated es transported safely
nonetheless motors demanding startled ally generate caps ghana stained demo mentions beds ap
afterward diary utility richards conspiracy conscious shining footsteps observer cyprus urged
loyalty developer probability olive upgraded gym miracle insects graves ourselves hydrogen amazon
katie tickets poets planes prevention witnessed dense jin randy tang warehouse monroe bang archived
elderly investigations alec granite mineral conflicts controlling aboriginal carlo mechanics stan
stark rhode skirt est bombs respected imposed limestone deny nominee memphis grabbing disabled
amusement frankfurt corn referendum varies slowed disk firms unconscious incredible clue sue twist
joins idaho chad developers computing destroyer mortal tucker kingston choices yu carson os whitney
geneva pretend dimension staged plateau maya freestyle rovers hiv tristan classroom prospect
honestly diploma lied thermal auxiliary feast unlikely morocco pounding treasury lithuania
considerably dish geological matching stumbled destroying marched brien advances cake nicole belle
settling measuring directing tuesday bassist capabilities stunned fraud torpedo anton wisdom
surveillance ruined lawsuit healthcare theorem halls trend aka horizontal dozens acquire lasting
swim hawk gorgeous fees vicinity decrease adoption tactics pakistani draws willie burke heath
algorithm integral powder elliott brigadier jackie tate varieties darker lately cigarette specimens
adds exploded finalist cia murders wilderness arguments nicknamed acceptance onwards manufacture
robertson jets tampa enterprises blog loudly composers nominations ai malta inquiry automobile
hosting rays tilted grief museums strategies furious euro equality cohen poison surrey wireless
governed ridiculous moses vanished barnes attract morrison istanbul absent rotation petition janet
satisfaction custody deliberately observatory comedian surfaces novelist strictly canterbury oslo
monks embrace ibm jealous photograph continent dorothy marina doc excess holden allegations
explaining stack avoiding lance storyline majesty poorly spike dos bradford raven travis classics
proven voltage pillow fists butt interpreted gage telegraph lens promising expelled casual collector
zones silly nintendo downstairs chef suspicious afl flies vacant uganda pregnancy condemned lutheran
estimates cheap decree saxon proximity stripped idiot deposits contrary presenter magnus glacier im
offense edwin upright bolt toss geographical environments delicate marking abstract xavier nails
windsor plantation occurring equity saskatchewan fears drifted sequences vegetation revolt sooner
fusion opposing nato skating secretly ruin lease edit flora anxiety ruby tel bout taxi emmy frost
rainbow compounds foundations rainfall assassination nightmare dominican achievements deserve
orlando intact armenia calgary valentine marion proclaimed theodore bells courtyard thigh gonzalez
console troop minimal monte everyday supporter terrorism buck openly presbyterian activists carpet
rubbing uprising cute conceived legally millennium cello velocity ji rescued cardiff rex concentrate
senators beard rendered glowing battalions scouts competitors sculptor catalogue arctic ion bicycle
wow glancing lawn gentleman lighthouse publish predicted calculated variants strain winston deceased
touchdowns brady caleb sinking echoed crush hon blessed protagonist hayes endangered magnitude
editors estimate responsibilities backup laying consumed sealed zurich lovers frustrated ahmed
kicking mit treasurer biblical refuse terrified pump agrees genuine imprisonment refuses plymouth
lou tara trembling antarctic ton learns crap crucial faction atop wrap lancaster odds hopkins erik
lyon snap locality tips empress crowned cal acclaimed chuckled clara sends mild towel wishing
assuming interviewed interactions eden cups helena indie beck batteries filipino wizard parted
traces rows idol albany delegates discussions notre instructed belgrade highways suggestion lauren
possess orientation alexandria abdul beats salary reunion ludwig alright wagner intimate pockets
slovenia hugged brighton merchants cruel stole trek slopes repairs enrollment politically underlying
promotional counting boeing isabella naming keen bacteria listing separately belfast ussr lithuanian
anybody ribs sphere martinez cock embarrassed proposals fragments nationals premises fin alpine
matched freely bounded sleeve gaming pier populated evident frances flooded frightened pour trainer
framed visitor challenging pig wickets infected email arose reward ecuador oblast vale shuttle bach
rankings forbidden cornwall accordance salem consumers bruno fantastic toes machinery resolved
julius remembering propaganda iceland bombardment tide contacts wives concerto macdonald albania
implement daisy tapped sudan helmet angela mistress crop sunk finest hostile boxer paths adjusted
habit ballot supervision soprano bullets wicked sunset regiments disappear lamp performs app rabbit
digging incidents entries dishes introducing freshman slot jill tackles baroque backs lone sponsor
destiny altogether convert consensus shapes demonstration basically feminist auction artifacts
strongest twitter halifax mighty smallest precise alexandra viola manuscripts dancers ari managers
monuments blades barracks springfield maiden consolidated electron berry airing wheat nobel
inclusion blair payments geography bee cc eleanor react manitoba su lineup fitness recreational
investments airborne disappointment edmonton viewing renovation infant bankruptcy roses aftermath
pavilion carpenter withdrawal ladder discussing popped reliable agreements rochester curves bombers
rao reverend decreased choosing stiff consulting naples crawford tracy ka ribbon cops crushed
deciding unified teenager accepting flagship explorer poles sanchez inspection revived skilled
induced exchanged flee locals tragedy swallow loading hanna demonstrate salvador flown contestants
civilization wanna rhodes fletcher hector knocking considers nash mechanisms sensed mentally walt
unclear renovated madame crews governmental undertaken monkey fatal armored copa caves governance
grasp perception certification froze damp tugged wyoming newman nerves curiosity graph withdraw
tunnels dull meredith moss exhibits neighbors communicate accuracy explored raiders republicans
secular kat superman penny freed update conviction wade ham likewise delegation gotta doll promises
technological myth nationality resolve convent sharon dig sip coordinator entrepreneur fold
capability synonym blown swan cursed jonas haired sofa canvas keeper rivalry rapper speedway swords
postal maxwell estonia potter recurring errors cognitive claws roberto wrestler ellie infinite ink
presumably finite staircase noel patricia nacional chill eternal tu preventing prussia fossil limbs
ernst frog perez rene pizza prussian molecules regulatory answering opinions sworn lengths
supposedly hypothesis upward habitats seating ancestors drank yield synthesis researcher modest
mothers peered voluntary homeland acclaim static valve luxembourg alto carroll fe receptor norton
ambulance johnston catholics depicting jointly elephant gloria mentor badge ahmad distinguish
remarked councils precisely allison advancing detection crowded cooperative ankle mercedes dagger
surrendered pollution commit subway jeffrey lesson sculptures provider membrane timothy rectangular
fiscal heating teammate basket particle anonymous deployment missiles courthouse proportion shoe sec
complaints forbes blacks abandon remind sizes overwhelming autobiography natalie risks contestant
countryside babies scorer invaded enclosed proceed hurling disorders reflecting continuously cruiser
graduates freeway investigated ore deserved maid blocking phillip jorge shakes dove mann variables
lacked burden accompanying que consistently organizing provisional complained endless tubes juice
georges krishna mick labels thriller laps arcade sage snail shannon fi laurence seoul vacation
presenting hire churchill surprisingly prohibited savannah technically testimony suited speeds toys
romans flowering measurement talented kay settings charleston expectations shattered achieving
triumph ceremonies portsmouth lanes mandatory loser stretching cologne realizes seventy cornell
careers webb americas budapest ava suspicion yo conrad sterling jessie rector transform organize
loans christine""".split()


def load_cmudict(path):
    d = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            word = re.sub(r"\(\d+\)$", "", parts[0].lower())
            if not re.fullmatch(r"[a-z][a-z'\-.]*", word):
                continue           # comments / punctuation entries
            if any(p.rstrip("012") not in PH_ID for p in parts[1:]):
                continue           # entries with stray symbols
            if word not in d:      # first pronunciation wins
                d[word] = parts[1:]
    return d


def encode_phones(arpabet):
    out = bytearray()
    for ph in arpabet:
        stress = 0
        if ph[-1].isdigit():
            stress = int(ph[-1])
            ph = ph[:-1]
        if ph not in PH_ID:
            raise ValueError(f"unknown phoneme {ph}")
        out.append(PH_ID[ph] | (min(stress, 2) << 6))
    return bytes(out)


def main():
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmudict", default=os.path.expanduser(
        "~/workspace/noema-v16-prep/g2p/cmudict.dict"))
    ap.add_argument("--corpus", default=os.path.join(
        repo, "models", "corpus.txt"))
    ap.add_argument("--count", type=int, default=7600,
                    help="frequency-list words to keep")
    ap.add_argument("--out-blob", default=os.path.expanduser(
        "~/workspace/noema-voice-packs/g2p.dict.bin"))
    ap.add_argument("--out-header", default=os.path.join(
        repo, "user", "g2p.h"))
    ap.add_argument("--no-header", action="store_true")
    args = ap.parse_args()

    cmu = load_cmudict(args.cmudict)
    print(f"cmudict: {len(cmu)} entries from {args.cmudict}")

    chosen = {}   # word -> arpabet list

    def take(word, why):
        if word in chosen:
            return
        if word in CUSTOM:
            chosen[word] = CUSTOM[word].split()
        elif word in cmu:
            chosen[word] = cmu[word]
        elif why in ("custom", "domain"):
            print(f"  note: {why} word not in cmudict, skipped: {word}")

    for w in FREQ[:args.count]:
        take(w, "freq")
    n_freq = len(chosen)
    # in-tree corpus words
    if os.path.exists(args.corpus):
        text = open(args.corpus, errors="ignore").read().lower()
        for w in sorted(set(re.findall(r"[a-z][a-z'-]*[a-z]|[a-z]", text))):
            take(w, "corpus")
    n_corpus = len(chosen)
    for w in DOMAIN:
        take(w, "domain")
    for w in CUSTOM:
        take(w, "custom")
    # number words must always be present (g2p.h speaks them by name)
    for w in ("zero one two three four five six seven eight nine ten "
              "eleven twelve thirteen fourteen fifteen sixteen "
              "seventeen eighteen nineteen twenty thirty forty fifty "
              "sixty seventy eighty ninety hundred thousand point "
              "percent first second third fourth fifth sixth seventh "
              "eighth ninth tenth eleventh twelfth twentieth thirtieth "
              "fortieth fiftieth sixtieth seventieth eightieth "
              "ninetieth hundredth thousandth").split():
        take(w, "domain")

    words = sorted(chosen)
    entries = []
    for w in words:
        wb = w.encode()
        pb = encode_phones(chosen[w])
        assert len(wb) <= 255 and len(pb) <= 255
        entries.append(bytes([len(wb)]) + wb + bytes([len(pb)]) + pb)
    n = len(entries)
    header = b"NG2P" + struct.pack("<III", 1, n, 16 + 4 * n)
    offsets, pos = [], 0
    for e in entries:
        offsets.append(pos)
        pos += len(e)
    blob = header + struct.pack(f"<{n}I", *offsets) + b"".join(entries)

    os.makedirs(os.path.dirname(args.out_blob), exist_ok=True)
    with open(args.out_blob, "wb") as f:
        f.write(blob)
    print(f"selected: {n} words ({n_freq} frequency + "
          f"{n_corpus - n_freq} corpus + {n - n_corpus} domain/custom)")
    print(f"blob: {args.out_blob}  {len(blob)} bytes "
          f"({len(blob)/1024:.1f} KiB; header 16 + offsets {4*n} + "
          f"entries {pos})")
    for probe in ("noema", "browser", "microphone", "nepal", "ready",
                  "loaded", "models", "search"):
        print(f"  {probe}: {' '.join(chosen.get(probe, ['<missing>']))}")

    if not args.no_header:
        with open(args.out_header, "w") as f:
            f.write(G2P_H_TEMPLATE)
        print(f"header: {args.out_header} "
              f"({len(G2P_H_TEMPLATE)} bytes, code only)")
    return 0


G2P_H_TEMPLATE = r'''/* Noema v1.7 grapheme-to-phoneme (G2P), freestanding, code only.
 *
 * The pronunciation dictionary is NOT compiled in: it lives in a
 * separate blob (g2p.dict.bin, generated by tools/voice/gen_g2p.py
 * from CMUdict, BSD-style licence) that the caller maps from a pack /
 * disk extent and passes in.  Rationale: ~7.9k pruned entries are
 * ~140 KiB of data; the ring-3 cell code cap is 256 KiB, so the table
 * must not ride in the code blob.  This header is a few KiB of code.
 * A NULL/short blob is legal: every word then goes through the
 * letter-rule fallback (worse, still intelligible for regular words).
 *
 * Blob format v1 (all integers little-endian):
 *   0  char[4]  "NG2P"
 *   4  u32      version = 1
 *   8  u32      entry count N
 *   12 u32      entries_offset (= 16 + 4*N)
 *   16 u32[N]   offset of each entry, relative to entries_offset;
 *               entries sorted by word, binary searched
 *   .. entry:   u8 word_len, word bytes (lowercase a-z, ' - .),
 *               u8 phone_len, phone bytes
 * Phone byte: phoneme id (0..39) | stress<<6 (stress 0/1/2, vowels).
 *
 * g2p_text() output stream additionally contains marker bytes:
 *   G2P_WORD_END (0xFE) between words, G2P_PAUSE_SHORT (0xFD) for
 *   , ; : , G2P_PAUSE_LONG (0xFC) for . ! , G2P_PAUSE_QUESTION (0xFB).
 *
 * No libc, no malloc, bounded: output capped by caller capacity,
 * words capped at 31 chars, numbers expanded 0..9999 (+ ordinals,
 * decimals digit-by-digit after "point", >9999 digit-by-digit).
 * GENERATED FILE: regenerate with tools/voice/gen_g2p.py (the C
 * template lives there); edit the template, not this copy.
 */
#ifndef NOEMA_G2P_H
#define NOEMA_G2P_H

enum {
    PH_SIL=0, PH_AA, PH_AE, PH_AH, PH_AO, PH_AW, PH_AY, PH_EH, PH_ER,
    PH_EY, PH_IH, PH_IY, PH_OW, PH_OY, PH_UH, PH_UW,
    PH_B, PH_CH, PH_D, PH_DH, PH_F, PH_G, PH_HH, PH_JH, PH_K, PH_L,
    PH_M, PH_N, PH_NG, PH_P, PH_R, PH_S, PH_SH, PH_T, PH_TH, PH_V,
    PH_W, PH_Y, PH_Z, PH_ZH, PH_COUNT
};
#define G2P_WORD_END      0xFE
#define G2P_PAUSE_SHORT   0xFD
#define G2P_PAUSE_LONG    0xFC
#define G2P_PAUSE_QUESTION 0xFB
#define G2P_ID(b)     ((b) & 63)
#define G2P_STRESS(b) (((b) >> 6) & 3)

static const char *const g2p_names[PH_COUNT] = {
    "SIL","AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW",
    "OY","UH","UW","B","CH","D","DH","F","G","HH","JH","K","L","M","N",
    "NG","P","R","S","SH","T","TH","V","W","Y","Z","ZH"
};
static const char *g2p_phoneme_name(int id){
    return (id>=0 && id<PH_COUNT) ? g2p_names[id] : "?";
}
static int g2p_is_vowel(int id){ return id>=PH_AA && id<=PH_UW; }

/* ---- blob access (bounds-checked; blob is untrusted pack data) ---- */
static unsigned g2p_rd32(const unsigned char *p){
    return (unsigned)p[0] | ((unsigned)p[1]<<8) |
           ((unsigned)p[2]<<16) | ((unsigned)p[3]<<24);
}
/* returns entry count, or -1 if blob missing/invalid */
static int g2p_dict_count(const unsigned char *blob, unsigned len){
    if(!blob || len<16) return -1;
    if(blob[0]!='N'||blob[1]!='G'||blob[2]!='2'||blob[3]!='P') return -1;
    if(g2p_rd32(blob+4)!=1) return -1;
    unsigned n=g2p_rd32(blob+8), off=g2p_rd32(blob+12);
    if(n>200000 || off!=16+4*n || off>len) return -1;
    return (int)n;
}
/* exact lookup of lowercase word[0..wlen).  Returns phoneme count
 * written to out, or 0 if absent/invalid. */
static int g2p_lookup(const unsigned char *blob, unsigned len,
                      const char *word, int wlen,
                      unsigned char *out, int cap){
    int n=g2p_dict_count(blob,len);
    if(n<=0 || wlen<=0) return 0;
    unsigned eoff=g2p_rd32(blob+12);
    int lo=0, hi=n-1;
    while(lo<=hi){
        int mid=(lo+hi)/2;
        unsigned eo=eoff+g2p_rd32(blob+16+4*(unsigned)mid);
        if(eo+1>len) return 0;
        int wl=blob[eo];
        if(eo+1+(unsigned)wl+1>len) return 0;
        const unsigned char *w=blob+eo+1;
        int m=wl<wlen?wl:wlen, cmp=0;
        for(int i=0;i<m;i++)
            if(w[i]!=(unsigned char)word[i]){ cmp=w[i]<(unsigned char)word[i]?-1:1; break; }
        if(!cmp) cmp = wl<wlen?-1:(wl>wlen?1:0);
        if(cmp==0){
            int pl=blob[eo+1+(unsigned)wl];
            const unsigned char *ph=w+wl+1;
            if((unsigned)(ph-blob)+(unsigned)pl>len) return 0;
            if(pl>cap) pl=cap;
            for(int i=0;i<pl;i++) out[i]=ph[i]; /* id | stress<<6 */
            return pl;
        }
        if(cmp<0) lo=mid+1; else hi=mid-1;
    }
    return 0;
}

/* ---- small helpers ---- */
static int g2p_len(const char *s){ int n=0; while(s[n]) n++; return n; }
static int g2p_eq(const char *a, const char *b){
    int i=0; while(a[i]&&a[i]==b[i]) i++; return a[i]==b[i];
}
static int g2p_ends(const char *w, int n, const char *suf){
    int m=g2p_len(suf); if(m>n) return 0;
    for(int i=0;i<m;i++) if(w[n-m+i]!=suf[i]) return 0;
    return 1;
}
struct g2p_out { unsigned char *buf; int cap; int n; int overflow; };
static void g2p_put(struct g2p_out *o, int byte){
    if(o->n<o->cap) o->buf[o->n++]=(unsigned char)byte;
    else o->overflow=1;
}
static void g2p_put_ph(struct g2p_out *o, int id, int stress){
    g2p_put(o, id | (stress<<6));
}

/* Function words: cap stress at 0 so prosody/duration destress them
 * (CMUdict lists citation stress for is/are/for/your/...). */
static int g2p_is_function(const char *w){
    static const char *const fw[] = {
        "a","an","the","and","or","but","of","to","in","on","at","for",
        "with","by","from","is","are","was","were","be","been","am",
        "it","its","this","that","as","if","so","than","then","there",
        "your","you","i","we","they","he","she","my","our","their",
        "his","her","me","him","us","them","do","does","did","have",
        "has","had","will","would","can","could","shall","should",0
    };
    for(int i=0;fw[i];i++) if(g2p_eq(w,fw[i])) return 1;
    return 0;
}

/* Morphological fallback: strip a suffix, look the stem up, then
 * append the suffix phonemes.  Handles plurals/past/gerund/-ly etc.
 * for words the pruned dictionary dropped.  Returns count or 0. */
static int g2p_morph(const unsigned char *blob, unsigned len,
                     const char *w, int n, struct g2p_out *o){
    char stem[32]; unsigned char ph[24];
    /* suffix table: strip, optional stem fixup code, appended ids.
     * fixup: 0 none, 1 add 'e', 2 ies->y handled by strip3+add y,
     *        3 undouble final consonant */
    static const struct { const char *suf; int fix; signed char add[4]; }
    rules[] = {
        {"ies",2,{PH_IY,PH_Z,-1,-1}}, {"ied",2,{PH_IY,PH_D,-1,-1}},
        {"ing",0,{PH_IH,PH_NG,-1,-1}}, {"ing",1,{PH_IH,PH_NG,-1,-1}},
        {"ing",3,{PH_IH,PH_NG,-1,-1}},
        {"ed",0,{PH_D,-1,-1,-1}}, {"ed",1,{PH_D,-1,-1,-1}},
        {"ed",3,{PH_D,-1,-1,-1}},
        {"es",0,{PH_IH,PH_Z,-1,-1}}, {"es",1,{PH_Z,-1,-1,-1}},
        {"s",0,{PH_Z,-1,-1,-1}},
        {"ly",0,{PH_L,PH_IY,-1,-1}}, {"ly",2,{PH_L,PH_IY,-1,-1}},
        {"er",0,{PH_ER,-1,-1,-1}}, {"er",1,{PH_ER,-1,-1,-1}},
        {"est",0,{PH_IH,PH_S,PH_T,-1}}, {"est",1,{PH_IH,PH_S,PH_T,-1}},
        {"ness",0,{PH_N,PH_IH,PH_S,-1}},
        {"ment",0,{PH_M,PH_AH,PH_N,PH_T}},
        {"ments",0,{PH_M,PH_AH,PH_N,PH_T}}, /* +S handled below via add[3] */
        {"ity",0,{PH_IH,PH_T,PH_IY,-1}},
        {"ful",0,{PH_F,PH_AH,PH_L,-1}},
        {"less",0,{PH_L,PH_AH,PH_S,-1}},
        {"ally",0,{PH_AH,PH_L,PH_IY,-1}},
        {0,0,{0,0,0,0}}
    };
    for(int r=0;rules[r].suf;r++){
        int sl=g2p_len(rules[r].suf);
        if(n-sl<2 || !g2p_ends(w,n,rules[r].suf)) continue;
        int m=n-sl;
        for(int i=0;i<m;i++) stem[i]=w[i];
        if(rules[r].fix==1) stem[m++]='e';
        else if(rules[r].fix==2) stem[m++]='y';
        else if(rules[r].fix==3){
            if(m<2 || stem[m-1]!=stem[m-2]) continue;
            m--;
        }
        stem[m]=0;
        int c=g2p_lookup(blob,len,stem,m,ph,(int)sizeof ph);
        if(!c) continue;
        /* voicing assimilation for -s/-es/-ed appends */
        int last=G2P_ID(ph[c-1]);
        for(int i=0;i<c;i++) g2p_put(o,ph[i]);
        for(int i=0;i<4 && rules[r].add[i]>=0;i++){
            int id=rules[r].add[i];
            if(id==PH_Z && (last==PH_P||last==PH_T||last==PH_K||
                            last==PH_F||last==PH_TH)) id=PH_S;
            if(id==PH_D && (last==PH_P||last==PH_K||last==PH_F||
                            last==PH_S||last==PH_SH||last==PH_CH)) id=PH_T;
            if(id==PH_D && (last==PH_T||last==PH_D)){
                g2p_put_ph(o,PH_IH,0);
            }
            if(id==PH_IH && rules[r].suf[0]=='e' && rules[r].suf[1]=='s' &&
               !(last==PH_S||last==PH_Z||last==PH_SH||last==PH_ZH||
                 last==PH_CH||last==PH_JH))
                continue; /* plain -es after non-sibilant: just /z/ or /s/ */
            g2p_put_ph(o,id,0);
            last=id;
        }
        if(g2p_eq(rules[r].suf,"ments")) g2p_put_ph(o,PH_S,0);
        return 1;
    }
    return 0;
}

/* ---- letter-rule fallback (OOV) ---- */
static int g2p_is_vowel_letter(char c){
    return c=='a'||c=='e'||c=='i'||c=='o'||c=='u';
}
/* Letter names, for spelling all-caps OOV initialisms (USB, HDMI). */
static const signed char g2p_letter_name[26][3] = {
    {PH_EY,-1,-1},{PH_B,PH_IY,-1},{PH_S,PH_IY,-1},{PH_D,PH_IY,-1},
    {PH_IY,-1,-1},{PH_EH,PH_F,-1},{PH_JH,PH_IY,-1},{PH_EY,PH_CH,-1},
    {PH_AY,-1,-1},{PH_JH,PH_EY,-1},{PH_K,PH_EY,-1},{PH_EH,PH_L,-1},
    {PH_EH,PH_M,-1},{PH_EH,PH_N,-1},{PH_OW,-1,-1},{PH_P,PH_IY,-1},
    {PH_K,PH_Y,PH_UW},{PH_AA,PH_R,-1},{PH_EH,PH_S,-1},{PH_T,PH_IY,-1},
    {PH_Y,PH_UW,-1},{PH_V,PH_IY,-1},{PH_D,PH_AH,PH_B},{PH_EH,PH_K,PH_S},
    {PH_W,PH_AY,-1},{PH_Z,PH_IY,-1}
};
static void g2p_spell(const char *w, int n, struct g2p_out *o){
    for(int i=0;i<n;i++){
        if(w[i]<'a'||w[i]>'z') continue;
        const signed char *ln=g2p_letter_name[w[i]-'a'];
        for(int j=0;j<3 && ln[j]>=0;j++)
            g2p_put_ph(o,ln[j], (j==0||g2p_is_vowel(ln[j]))&&i==n-1?1:0);
        if(w[i]=='w') g2p_put_ph(o,PH_AH,0), g2p_put_ph(o,PH_L,0),
                       g2p_put_ph(o,PH_Y,0), g2p_put_ph(o,PH_UW,0);
    }
}

static void g2p_rules(const char *w, int n, struct g2p_out *o){
    int start=o->n;
    /* silent-e: vowel + consonant + final e lengthens the vowel */
    int magic_e = n>=3 && w[n-1]=='e' && !g2p_is_vowel_letter(w[n-2]) &&
                  g2p_is_vowel_letter(w[n-3]);
    for(int i=0;i<n;){
        char c=w[i], c1=i+1<n?w[i+1]:0, c2=i+2<n?w[i+2]:0;
        /* multi-letter graphemes first */
        if(c=='t'&&c1=='i'&&c2=='o'&&i+3<n&&w[i+3]=='n'){
            g2p_put_ph(o,PH_SH,0); g2p_put_ph(o,PH_AH,0); g2p_put_ph(o,PH_N,0);
            i+=4; continue;
        }
        if(c=='s'&&c1=='i'&&c2=='o'&&i+3<n&&w[i+3]=='n'){
            g2p_put_ph(o,PH_ZH,0); g2p_put_ph(o,PH_AH,0); g2p_put_ph(o,PH_N,0);
            i+=4; continue;
        }
        if(c=='c'&&c1=='h'){ g2p_put_ph(o,(c2=='r'||c2=='l')?PH_K:PH_CH,0); i+=2; continue; }
        if(c=='s'&&c1=='h'){ g2p_put_ph(o,PH_SH,0); i+=2; continue; }
        if(c=='t'&&c1=='h'){
            int voiced = i>0 && g2p_is_vowel_letter(w[i-1]) &&
                         g2p_is_vowel_letter(c2);
            g2p_put_ph(o,voiced?PH_DH:PH_TH,0); i+=2; continue;
        }
        if(c=='p'&&c1=='h'){ g2p_put_ph(o,PH_F,0); i+=2; continue; }
        if(c=='w'&&c1=='h'){ g2p_put_ph(o,PH_W,0); i+=2; continue; }
        if(c=='c'&&c1=='k'){ g2p_put_ph(o,PH_K,0); i+=2; continue; }
        if(c=='n'&&c1=='g'){ g2p_put_ph(o,PH_NG,0); i+=2;
            if(i<n&&w[i]=='g') g2p_put_ph(o,PH_G,0), i++;
            continue; }
        if(c=='q'&&c1=='u'){ g2p_put_ph(o,PH_K,0); g2p_put_ph(o,PH_W,0); i+=2; continue; }
        if(c=='k'&&c1=='n'&&i==0){ g2p_put_ph(o,PH_N,0); i+=2; continue; }
        if(c=='w'&&c1=='r'&&i==0){ g2p_put_ph(o,PH_R,0); i+=2; continue; }
        if(c=='g'&&c1=='h'){ if(i==0) g2p_put_ph(o,PH_G,0);
            else if(i+2>=n) g2p_put_ph(o,PH_F,0);
            i+=2; continue; }
        if(c=='m'&&c1=='b'&&i+2>=n){ g2p_put_ph(o,PH_M,0); i+=2; continue; }
        /* vowel teams */
        if(g2p_is_vowel_letter(c)&&g2p_is_vowel_letter(c1)){
            int id=-1, adv=2;
            if(c=='e'&&c1=='e') id=PH_IY;
            else if(c=='e'&&c1=='a') id=PH_IY;
            else if(c=='o'&&c1=='o') id=(c2=='k')?PH_UH:PH_UW;
            else if(c=='o'&&c1=='u') id=PH_AW;
            else if(c=='o'&&c1=='w') id=PH_OW;
            else if(c=='a'&&c1=='i') id=PH_EY;
            else if(c=='a'&&c1=='y') id=PH_EY;
            else if(c=='o'&&c1=='a') id=PH_OW;
            else if(c=='i'&&c1=='e') id=(i+2>=n)?PH_AY:PH_IY;
            else if(c=='e'&&c1=='i') id=PH_EY;
            else if(c=='a'&&c1=='u') id=PH_AO;
            else if(c=='a'&&c1=='w') id=PH_AO;
            else if(c=='o'&&c1=='i') id=PH_OY;
            else if(c=='o'&&c1=='y') id=PH_OY;
            else if(c=='u'&&c1=='e') id=PH_UW;
            else if(c=='i'&&c1=='a') { g2p_put_ph(o,PH_IY,0); id=PH_AH; }
            else if(c=='i'&&c1=='o') { g2p_put_ph(o,PH_IY,0); id=PH_AH; }
            else if(c=='e'&&c1=='o') { g2p_put_ph(o,PH_IY,0); id=PH_AH; }
            if(id>=0){ g2p_put_ph(o,id,0); i+=adv; continue; }
            /* else fall through: first vowel alone, next iter takes c1 */
        }
        if(c=='e'&&i==n-1&&n>2){ i++; continue; } /* silent final e */
        if(g2p_is_vowel_letter(c)){
            int id;
            int magic = magic_e && i==n-3;
            switch(c){
            case 'a': id=magic?PH_EY:(c1=='r'?PH_AA:PH_AE); break;
            case 'e': id=magic?PH_IY:(c1=='r'?PH_ER:PH_EH); break;
            case 'i': id=magic?PH_AY:(c1=='r'?PH_ER:PH_IH); break;
            case 'o': id=magic?PH_OW:(c1=='r'?PH_AO:PH_AA); break;
            default:  id=magic?PH_Y:PH_AH; if(magic){ g2p_put_ph(o,PH_Y,0); id=PH_UW; }
                      else if(c1=='r') id=PH_ER;
                      break;
            }
            g2p_put_ph(o,id,0);
            if(c1=='r'&&!magic) i++; /* r absorbed into r-colored vowel */
            i++; continue;
        }
        if(c=='y'){
            if(i==0&&g2p_is_vowel_letter(c1)) g2p_put_ph(o,PH_Y,0);
            else if(i==n-1) g2p_put_ph(o,n<=3?PH_AY:PH_IY,0);
            else if(g2p_is_vowel_letter(c1)) g2p_put_ph(o,PH_Y,0);
            else g2p_put_ph(o,PH_IH,0);
            i++; continue;
        }
        /* consonants; collapse doubles */
        if(c==c1 && c!='c'){ /* emit once below, skip twin next round */ }
        int id=-1;
        switch(c){
        case 'b': id=PH_B; break;
        case 'c': id=(c1=='e'||c1=='i'||c1=='y')?PH_S:PH_K; break;
        case 'd': id=PH_D; break;
        case 'f': id=PH_F; break;
        case 'g': id=(c1=='e'||c1=='i'||c1=='y')?PH_JH:PH_G; break;
        case 'h': id=PH_HH; break;
        case 'j': id=PH_JH; break;
        case 'k': id=PH_K; break;
        case 'l': id=PH_L; break;
        case 'm': id=PH_M; break;
        case 'n': id=PH_N; break;
        case 'p': id=PH_P; break;
        case 'q': id=PH_K; break;
        case 'r': id=PH_R; break;
        case 's': id=(i>0&&i==n-1&&g2p_is_vowel_letter(w[i-1]))?PH_Z:PH_S; break;
        case 't': id=PH_T; break;
        case 'v': id=PH_V; break;
        case 'w': id=PH_W; break;
        case 'x': g2p_put_ph(o,PH_K,0); id=PH_S; break;
        case 'z': id=PH_Z; break;
        default: break;
        }
        if(id>=0) g2p_put_ph(o,id,0);
        i++;
        if(i<n && w[i]==c && !g2p_is_vowel_letter(c)) i++; /* double cons */
    }
    /* stress: first vowel primary, rest unstressed (AH stays schwa) */
    int done=0;
    for(int i=start;i<o->n;i++){
        int id=G2P_ID(o->buf[i]);
        if(g2p_is_vowel(id)){
            o->buf[i]=(unsigned char)(id | ((done?0:1)<<6));
            done=1;
        }
    }
    if(o->n==start) g2p_put_ph(o,PH_AH,1); /* never emit empty word */
}

/* One word (already lowercased, apostrophes kept) -> phonemes.
 * was_caps: original was ALL-CAPS (initialism spelling fallback). */
static void g2p_word(const unsigned char *blob, unsigned len,
                     const char *w, int n, int was_caps,
                     struct g2p_out *o){
    unsigned char ph[24];
    int c=g2p_lookup(blob,len,w,n,ph,(int)sizeof ph);
    if(!c && n>2 && w[n-2]=='\'' && w[n-1]=='s') /* possessive */
        c=g2p_lookup(blob,len,w,n-2,ph,(int)sizeof ph),
        c=c?c:0, (void)0;
    if(c){
        int fn=g2p_is_function(w);
        for(int i=0;i<c;i++){
            int b=ph[i];
            if(fn && G2P_STRESS(b)>0) b=G2P_ID(b); /* destress */
            g2p_put(o,b);
        }
        if(n>2 && w[n-2]=='\'' && w[n-1]=='s' &&
           g2p_lookup(blob,len,w,n,ph,1)==0)
            g2p_put_ph(o,PH_Z,0);
        return;
    }
    /* contraction suffixes on a known stem */
    static const struct { const char *suf; signed char add[3]; } contr[] = {
        {"n't",{PH_N,PH_T,-1}}, {"'re",{PH_ER,-1,-1}},
        {"'ve",{PH_AH,PH_V,-1}}, {"'ll",{PH_AH,PH_L,-1}},
        {"'d",{PH_D,-1,-1}}, {"'m",{PH_AH,PH_M,-1}},
        {"'s",{PH_Z,-1,-1}}, {0,{0,0,0}}
    };
    for(int r=0;contr[r].suf;r++){
        int sl=g2p_len(contr[r].suf);
        if(n-sl<1 || !g2p_ends(w,n,contr[r].suf)) continue;
        char stem[32]; int m=n-sl;
        for(int i=0;i<m;i++) stem[i]=w[i];
        if(g2p_eq(contr[r].suf,"n't") && m>0 && stem[m-1]=='n') m--;
        stem[m]=0;
        c=g2p_lookup(blob,len,stem,m,ph,(int)sizeof ph);
        if(c){
            for(int i=0;i<c;i++) g2p_put(o,ph[i]);
            for(int i=0;i<3&&contr[r].add[i]>=0;i++)
                g2p_put_ph(o,contr[r].add[i],0);
            return;
        }
    }
    if(g2p_morph(blob,len,w,n,o)) return;
    if(was_caps && n>=2 && n<=4){ g2p_spell(w,n,o); return; }
    /* strip apostrophes for the rule engine */
    char clean[32]; int m=0;
    for(int i=0;i<n&&m<31;i++) if(w[i]!='\'') clean[m++]=w[i];
    clean[m]=0;
    if(m) g2p_rules(clean,m,o);
}

/* ---- numbers ---- */
static const char *const g2p_ones[20] = {
    "zero","one","two","three","four","five","six","seven","eight",
    "nine","ten","eleven","twelve","thirteen","fourteen","fifteen",
    "sixteen","seventeen","eighteen","nineteen"
};
static const char *const g2p_tens[10] = {
    "","","twenty","thirty","forty","fifty","sixty","seventy",
    "eighty","ninety"
};
static void g2p_say_word(const unsigned char *blob, unsigned len,
                         const char *w, struct g2p_out *o, int *first){
    if(!*first) g2p_put(o,G2P_WORD_END);
    *first=0;
    g2p_word(blob,len,w,g2p_len(w),0,o);
}
static void g2p_number(const unsigned char *blob, unsigned len,
                       int v, int ordinal, struct g2p_out *o){
    /* build word list (<=8 words) then speak, ordinalizing the last */
    const char *words[8]; int nw=0;
    if(v>=1000){ words[nw++]=g2p_ones[v/1000]; words[nw++]="thousand"; v%=1000; }
    if(v>=100){ words[nw++]=g2p_ones[v/100]; words[nw++]="hundred"; v%=100; }
    if(v>=20){ words[nw++]=g2p_tens[v/10]; if(v%10) words[nw++]=g2p_ones[v%10]; }
    else if(v>0 || nw==0) words[nw++]=g2p_ones[v];
    static const struct { const char *from, *to; } ord[] = {
        {"one","first"},{"two","second"},{"three","third"},
        {"five","fifth"},{"eight","eighth"},{"nine","ninth"},
        {"twelve","twelfth"},{"twenty","twentieth"},{"thirty","thirtieth"},
        {"forty","fortieth"},{"fifty","fiftieth"},{"sixty","sixtieth"},
        {"seventy","seventieth"},{"eighty","eightieth"},
        {"ninety","ninetieth"},{"hundred","hundredth"},
        {"thousand","thousandth"},{0,0}
    };
    int first=1;
    for(int i=0;i<nw;i++){
        const char *w=words[i];
        char buf[16];
        if(ordinal && i==nw-1){
            int done=0;
            for(int j=0;ord[j].from;j++)
                if(g2p_eq(w,ord[j].from)){ w=ord[j].to; done=1; break; }
            if(!done){ /* four->fourth, six->sixth, ... */
                int m=g2p_len(w);
                for(int j=0;j<m;j++) buf[j]=w[j];
                buf[m]='t'; buf[m+1]='h'; buf[m+2]=0; w=buf;
            }
        }
        g2p_say_word(blob,len,w,o,&first);
    }
}

/* Text -> phoneme/marker stream.  Returns byte count, or -1 on
 * output overflow.  blob may be NULL (rules-only mode). */
static int g2p_text(const unsigned char *blob, unsigned len,
                    const char *text, unsigned char *out, int cap){
    struct g2p_out o; o.buf=out; o.cap=cap; o.n=0; o.overflow=0;
    int need_word_end=0;
    for(int i=0;text[i];){
        char ch=text[i];
        if((ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')){
            char w[32]; int n=0, caps=1, any_lower=0;
            while(text[i]&&(((text[i]>='a'&&text[i]<='z')||
                             (text[i]>='A'&&text[i]<='Z'))||
                            (text[i]=='\''&&n>0&&
                             ((text[i+1]>='a'&&text[i+1]<='z')||
                              (text[i+1]>='A'&&text[i+1]<='Z'))))){
                char c=text[i++];
                if(c>='a'&&c<='z') any_lower=1;
                if(c>='a'&&c<='z') c=(char)(c-'a'+'A');
                else if(c>='A'&&c<='Z') { /* stays */ }
                if(c>='A'&&c<='Z') w[n<31?n++:n]=(char)(c-'A'+'a');
                else if(n<31) w[n++]=c;
                if(any_lower) caps=0;
            }
            w[n]=0;
            if(need_word_end) g2p_put(&o,G2P_WORD_END);
            g2p_word(blob,len,w,n,caps&&n>=2,&o);
            need_word_end=1;
        } else if(ch>='0'&&ch<='9'){
            long v=0; int digits=0; char dig[16];
            while(text[i]>='0'&&text[i]<='9'){
                if(digits<15) dig[digits]=text[i];
                v=v*10+(text[i]-'0'); digits++; i++;
            }
            dig[digits<15?digits:15]=0;
            int ordinal=0;
            if((text[i]=='s'&&text[i+1]=='t')||(text[i]=='n'&&text[i+1]=='d')||
               (text[i]=='r'&&text[i+1]=='d')||(text[i]=='t'&&text[i+1]=='h')){
                /* only if not part of a longer word */
                char after=text[i+2];
                if(!((after>='a'&&after<='z')||(after>='A'&&after<='Z'))){
                    ordinal=1; i+=2;
                }
            }
            if(need_word_end) g2p_put(&o,G2P_WORD_END);
            if(v<=9999 && digits<=4) g2p_number(blob,len,(int)v,ordinal,&o);
            else { /* digit by digit */
                int first=1;
                for(int d=0;d<digits&&d<15;d++)
                    g2p_say_word(blob,len,g2p_ones[dig[d]-'0'],&o,&first);
            }
            /* decimal part: .5 -> point five */
            if(text[i]=='.'&&text[i+1]>='0'&&text[i+1]<='9'){
                i++;
                g2p_put(&o,G2P_WORD_END);
                int first=1;
                g2p_say_word(blob,len,"point",&o,&first);
                while(text[i]>='0'&&text[i]<='9'){
                    g2p_put(&o,G2P_WORD_END);
                    first=1;
                    g2p_say_word(blob,len,g2p_ones[text[i]-'0'],&o,&first);
                    i++;
                }
            }
            if(text[i]=='%'){
                i++; g2p_put(&o,G2P_WORD_END);
                int first=1; g2p_say_word(blob,len,"percent",&o,&first);
            }
            need_word_end=1;
        } else {
            i++;
            int pause=0;
            if(ch==','||ch==';'||ch==':') pause=G2P_PAUSE_SHORT;
            else if(ch=='.'||ch=='!') pause=G2P_PAUSE_LONG;
            else if(ch=='?') pause=G2P_PAUSE_QUESTION;
            else if(ch=='\n') pause=G2P_PAUSE_SHORT;
            if(pause && o.n>0){
                g2p_put(&o,pause);
                need_word_end=0;
            }
        }
        if(o.overflow) return -1;
    }
    return o.overflow?-1:o.n;
}

#endif /* NOEMA_G2P_H */'''

if __name__ == "__main__":
    sys.exit(main())
