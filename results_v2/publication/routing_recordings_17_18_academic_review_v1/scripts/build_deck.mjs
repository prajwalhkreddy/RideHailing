// Documentation only. Editable slides from frozen, reconciled evidence.
import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
const out=process.argv[2], render=process.argv[3];
if(!out||!render) throw Error('Usage: build_deck.mjs PACKAGE RENDER_DIR');
await fs.mkdir(render,{recursive:true});
const content=JSON.parse(await fs.readFile(path.join(out,'report_content.json'),'utf8'));
const C={ink:'#172531', muted:'#526270', blue:'#225EA8', green:'#27876D', orange:'#B66B1D', pale:'#F1F4F7', rule:'#D9E1E7'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
function box(s,x,y,w,h,fill=C.pale,line='none'){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:line,width:line==='none'?0:1}});}
function text(s,t,x,y,w,h,size=26,bold=false,color=C.ink){let sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=t;sh.text.style={fontFamily:'Arial',typeface:'Arial',fontSize:size,bold,color,verticalAlignment:'top',wrap:'square',autoFit:'none',insets:{left:0,right:0,top:0,bottom:0}};return sh;}
function base(title,source,num){const s=p.slides.add();s.background.fill='#FFFFFF';text(s,'NYC ROUTING RESEARCH  /  RECORDINGS 17–18',48,22,1180,28,20,true,C.blue);text(s,title,48,65,1180,116,48,true);box(s,48,675,1184,1,C.rule);text(s,source,48,686,1140,26,18,false,C.muted);text(s,String(num).padStart(2,'0'),1190,682,42,28,22,true,C.blue);return s;}
function para(s,title,t,x,y,w=360){text(s,title,x,y,w,45,29,true,C.blue);text(s,t,x,y+49,w,190,26);}
async function fig(s,name,x,y,w,h){let b=await fs.readFile(path.join(out,'figures',name));s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:name,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function table(s,heads,rows,x,y,widths,rowH=45,font=24){let yy=y;for(let i=-1;i<rows.length;i++){let xx=x;for(let j=0;j<heads.length;j++){box(s,xx,yy,widths[j]-2,rowH-1,i<0?'#E9EFF5':i%2?'#F7F9FB':'#FFFFFF');text(s,i<0?heads[j]:String(rows[i][j]),xx+10,yy+8,widths[j]-20,rowH-10,font,i<0);xx+=widths[j];}yy+=rowH;}}
function diagram(s,dy=0){
 text(s,'PUBLIC INPUT',55,185+dy,350,34,24,true,C.blue);text(s,'PRIVATE DRIVER / LOCAL LEARNER',430,185+dy,455,34,24,true,C.green);text(s,'PLATFORM',945,185+dy,240,34,24,true,C.blue);
 box(s,55,230+dy,310,190,'#EDF3FA');text(s,'Causal mean + population SD\n18D / 36D / 54D\nGeometry + support masks',73,250+dy,275,155,26);
 box(s,430,230+dy,435,190,'#EDF7F3');text(s,'Simulated private Pmin → raw U1\nTeacher Y → masked CE\nLocal Adam; preferences stay local',448,250+dy,400,155,26);
 box(s,945,230+dy,285,190,'#EDF3FA');text(s,'Equal-client FedAvg\nGlobal nine-action\nresponse probabilities',962,250+dy,250,155,26);
 text(s,'→',377,290+dy,46,48,38,true);text(s,'→',884,290+dy,45,48,38,true);
 text(s,'Global weights return to all 1,000 clients next round',430,440+dy,790,45,26,true,C.blue);
 box(s,55,508+dy,1175,98,C.pale);text(s,'Broader Master: CNN → OD pricing → dispatch → private routing / EV charging\nThese integrated components are outside the standalone campaigns.',74,519+dy,1130,78,25);
}
// An editable native diagram also supplies the report figure.
const dp=Presentation.create({slideSize:{width:1280,height:720}});const ds=dp.slides.add();ds.background.fill='#FFFFFF';text(ds,'Public statistics, private utility and NONPRIVATE learning',48,62,1184,100,42,true);diagram(ds,-5);text(ds,'No formal privacy guarantee: parameter updates are shared. Sources S1–S2.',55,641,1175,38,23,false,C.muted);
await fs.writeFile(path.join(out,'figures/architecture.png'),new Uint8Array(await (await dp.export({slide:ds,format:'png',scale:2})).arrayBuffer()));
await (await PresentationFile.exportPptx(dp)).save(path.join(out,'figures/architecture_editable.pptx'));
let s=base('What did the completed routing studies establish?','23 December 2026 · Documentation-only review · Source IDs map to the report and README',1);
text(s,'Learning beyond\none-hop observations',48,185,750,185,68,true);
text(s,'18D / 36D / 54D • NONPRIVATE FedAvg\nFrozen offline evaluation; no new experiment',52,386,760,85,30);
box(s,865,188,365,410,C.pale);text(s,'Main finding',888,214,310,45,30,true,C.blue);text(s,'54D slightly improves one fixed-teacher KL.\n\n18D has the strongest immediate modeled U1.\n\nUseful convergence remains unproved.',888,275,310,300,27);
text(s,'Five main arms complete. Four exact Recording 17 baseline conditions remain pending.',52,560,760,82,28,true,C.blue);
s=base('Where does standalone routing fit?','S1–S2 · Master architecture and standalone research boundary',2);diagram(s);
s=base('What is learned—and what remains private?','S2 §§1,4,8 · S6 · Raw saved statistics; no quantized teacher calculation',3);
para(s,'PRIVATE UTILITY','Pmin = c × 22.354198 USD\nc ∈ {0.5, 1.0, 1.5}\n\nU1 = ½ erfc[(Pmin − μ) /\n(√2 max(SD, 10⁻⁶))]',50,190,545);
para(s,'PUBLIC POLICY','Ordered [μ, population SD] pairs.\nNo private Pmin or client identity.\n\nNine logits → one masked softmax.\nTeacher Y comes from raw U1.',670,190,560);
box(s,50,480,1180,141,C.pale);text(s,'Routing-only Equation (19):  Cᵢ = −mean log pᵢ(Y | s)\nStable masked CE; this Y-only study excludes charging Z.\nModeled price opportunity is not measured satisfaction.',70,495,1135,110,28,true);
s=base('How do local learning and FedAvg connect?','S2 §§1,4,8 · S6 · Equation (21), saved local memories and frozen controls',4);
const steps=[['1  Broadcast','Global weights to each client'],['2  Local update','One Adam step; batch 64; LR 0.001'],['3  Aggregate','Equal mean of 1,000 parameter sets'],['4  Repeat','500 genuine rounds; Adam moments persist']];steps.forEach((a,i)=>{box(s,50,185+103*i,730,87,i%2?C.pale:'#EDF3FA');text(s,a[0],70,195+103*i,240,38,27,true,C.blue);text(s,a[1],315,198+103*i,445,65,25);});
text(s,'32 million presentations\n500,000 optimizer updates\n192 memories per client',832,195,400,135,29,true);text(s,'Recorded teacher example:\nclient 21, origin 52,\n6 January, 05:00 UTC.\nThree tied maxima → NE\nunder north-first ordering.\n\nNONPRIVATE: local retention\nis not differential privacy.',832,355,395,280,25);
s=base('Recording 16 exposed a behavioral failure','S5 · Preserved original studies, stable-CE audit and Adam-reset control',5);
await fig(s,'stay_dominance.png',48,180,1180,280);
text(s,'623,971 / 624,000 predictions were STAY per original arm. Centralized fitting improved training discrimination, but development CE remained poor.',52,477,1180,76,27);
text(s,'A probability-underflow reporting defect was corrected in logit space. Adam reset left confusion, balanced accuracy and non-STAY recall unchanged; averaging itself is not proven defective.',52,565,1180,93,25,true,C.blue);
s=base('E7 improves the one-hop comparison; E4 does not','S6 · MIXED: 7,384 February contexts; all arms 500 rounds; CE in nats',6);
table(s,['Arm / hidden widths','Accuracy','Stable CE','Expected U1'],[['E1 / 64–32','20.77%','1.879179','0.763389'],['E4 / 64–32 + 10 bins','17.08%','1.996557','0.763404'],['E7 / 128–64','34.19%','1.708501','0.774772']],50,182,[420,235,235,290],47,26);
await fig(s,'onehop_loss.png',48,390,840,266);text(s,'Only model inputs are quantized in E4.\n\nAll teacher labels use identical raw statistics.\n\nNo 36D/54D quantized curves exist.',913,407,315,230,25);
s=base('More observed cells still mean nine physical actions','S11–S12 · Approved nested membership and path contracts; 142 valid 3-km grids',7);
await fig(s,'geometry.png',45,184,1190,390);
text(s,'18D: 9 cells  |  36D: 18 cells including R13  |  54D: 27 cells including R36',52,568,1180,42,28,true);
text(s,'Teachers expand too. Targets map to a feasible first hop; north-first ties and target/first-hop support are preserved.',52,615,1180,52,24);
s=base('What do 500 rounds show about stability?','S11–S14 · Equal-client local pre-update CE; these are not global development losses',8);
await fig(s,'threehop_loss.png',45,178,905,395);
text(s,'Final local CE\n18D  0.897283\n36D  0.828288\n54D  0.781225',972,190,260,190,27,true,C.blue);
text(s,'Final client SD\n0.385 / 0.395 / 0.375\n\nDifferent teachers.\nUseful convergence\nis not established.',972,402,260,235,25);
text(s,'Late-50-round variability remains measurable; negative slopes alone do not establish a stable or useful policy.',50,585,895,68,28);
s=base('Does the learned distribution match vehicle responses?','S6–S7 · Saved common-state example; action order STAY,N,NE,E,SE,S,SW,W,NW',9);
await fig(s,'response.png',45,179,1190,363);
text(s,'p = frozen masked policy probabilities. q = independent empirical raw-U1 responses.\nCompare KL(q || p) and per-context Euclidean distance; use identical contexts and masks.',52,560,1170,80,28);
s=base('Do findings persist across preferences and controls?','S8–S9, S13 · Dimensionless expected immediate U1; homogeneous scenarios are evaluations',10);
table(s,['Preference','18D','36D','54D'],[['c = 0.5','0.899477','0.892617','0.891294'],['c = 1.0','0.748059','0.734262','0.731540'],['c = 1.5','0.552077','0.534400','0.531637'],['MIXED 500/250/250','0.774772','0.763474','0.761441']],50,186,[520,220,220,220],54,27);
text(s,'Capacity benefit reproduced in the E1/E7 seed42 and seed43 pairs; two seeds do not establish general robustness.',52,480,1170,75,27,true,C.blue);
text(s,'Negative rate control: 0.1/r increased MIXED KL by 0.400142 and reduced expected U1 by 0.020366. No repeat is warranted from this evidence alone.',52,572,1170,78,26);
s=base('The fixed three-hop teacher gives a mixed ranking','S13–S14 · MIXED, fixed 54D teacher, 7,384 contexts; all 36 comparisons preserved',11);
await fig(s,'matched_kl.png',42,177,675,482);
text(s,'Policy     KL(q || p)\n18D         1.575167\n36D         1.411380\n54D         1.408776',765,190,465,185,30,true,C.blue);
text(s,'36D accuracy: 40.99%\n54D accuracy: 38.90%\n\n36D non-STAY recall: 35.38%\n54D non-STAY recall: 33.88%\n\nSmall KL advantage ≠ robust\n54D superiority.',765,395,465,240,27);
s=base('Immediate modeled utility favors 18D','S13 · Identical February contexts; expected and greedy are separate estimands',12);
table(s,['Policy','MIXED expected U1','MIXED greedy U1'],[['18D E7','0.774772','0.797035'],['36D','0.763474','0.769738'],['54D','0.761441','0.764252']],50,184,[300,440,440],57,29);
await fig(s,'immediate_utility.png',50,424,850,233);
text(s,'18D leads in every\npreference group.\n\nThese are offline raw-U1\nscores, not trajectories,\ndispatch or satisfaction.',937,435,295,208,26);
s=base('A better distant target can mean a weaker first hop','S13–S14 · Native teachers; static opportunity, not executed multi-step utility',13);
await fig(s,'teacher_gap.png',45,178,695,478);
text(s,'MIXED teacher U1\n             Target  → First hop\n18D      0.916595 → 0.916595\n36D      0.959726 → 0.860011\n54D      0.977938 → 0.844917',770,190,460,240,26,true,C.blue);
text(s,'Expanded destinations change the teacher. Better imitation need not increase immediate utility.\n\nA horizon explanation is plausible, not an observed multi-step benefit.',770,453,460,180,26);
s=base('What is verified—and what remains limited?','S1–S16 · Original scientific contracts, source tables and checkpoint fingerprints retained',14);
para(s,'VERIFIED','36 matched distribution rows.\n12 preference–policy U1 rows.\nFive primary checkpoint hashes.\n500 rounds per completed arm.\nEWMA Eq. 5/6: saved-slot match.\nNo new model execution.',50,190,560);
para(s,'LIMITATIONS','One main multi-hop seed.\nDevelopment exposure.\nAsymmetric selected geometry.\nSynthetic private preferences.\nAll-participant NONPRIVATE setting.\nNo demonstrated physical benefit.',670,190,560);
box(s,50,510,1180,125,C.pale);text(s,'Source preservation is explicit. Two earlier table decimals differed by ≤2 float64 units; authoritative values are retained. Rounded findings are unchanged. Original journal file was not located in the bounded source collection.',70,527,1135,96,25);
s=base('Which required work is still unfinished?','Recording17 §7; Recording18 privacy phase; full Combined Master obligations',15);
table(s,['Status','Source-required item'],[['COMPLETE','E1/E4/E7; 36D/54D 128–64; matched validation'],['PENDING','36D/54D 64–32 normalized (E2/E3)'],['PENDING','36D/54D 64–32 quantized (E5/E6)'],['BLOCKED / PENDING','Privacy mechanism / matched robustness'],['PARTIAL','Broader Master integration and evaluation']],50,184,[345,835],56,26);
text(s,'Next milestone: the four exact missing 64–32 conditions, only after separate execution authorization. Freeze privacy assumptions before any DP campaign.',52,550,1170,78,28,true,C.blue);
text(s,'Approved geometry stays closed. Optional multi-step M1–M7 work is not a required next step.',52,632,1170,36,24);
// Render every slide, retain layout data for independent geometry checks.
for (let i=0;i<p.slides.items.length;i++) {let slide=p.slides.items[i],stem=`slide-${String(i+1).padStart(2,'0')}`;await fs.writeFile(path.join(render,stem+'.png'),new Uint8Array(await(await p.export({slide,format:'png',scale:1.5})).arrayBuffer()));await fs.writeFile(path.join(render,stem+'.layout.json'),await(await slide.export({format:'layout'})).text());}
await(await PresentationFile.exportPptx(p)).save(path.join(out,'routing_research_slides.pptx'));
console.log(JSON.stringify({slides:p.slides.items.length,render_dir:render,architecture:'figures/architecture.png'}));
