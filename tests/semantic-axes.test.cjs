const test=require('node:test');
const assert=require('node:assert/strict');
const {INPUTS,selectAutoAxes,build,pca}=require('../semantic-axes.js');

const rows=[
 {id:'a',category:'パウンドケーキ',flour:'薄力粉',egg:100,sugar:100,fat:83,liquid:0,bp:1,color:'#b85b18'},
 {id:'b',category:'パウンドケーキ',flour:'薄力粉',egg:110,sugar:95,fat:80,liquid:5,bp:1,color:'#b85b18'},
 {id:'c',category:'ジェノワーズ',flour:'薄力粉',egg:190,sugar:95,fat:20,liquid:20,bp:0,color:'#2468d1'},
 {id:'d',category:'ジェノワーズ',flour:'薄力粉',egg:200,sugar:100,fat:18,liquid:22,bp:0,color:'#2468d1'},
 {id:'e',category:'シフォンケーキ',flour:'薄力粉',egg:300,sugar:100,fat:50,liquid:65,bp:2,color:'#15945c'},
 {id:'f',category:'シフォンケーキ',flour:'薄力粉',egg:290,sugar:105,fat:48,liquid:70,bp:2,color:'#15945c'}
];
const anchors=[{id:'pound',name:'パウンドケーキ',egg:100,sugar:100,fat:83,liquid:0,bp:1,color:'#b85b18'}];

test('pound coordinate mode uses egg, sugar and pure fat in that order',()=>{
 const model=build(rows,anchors,'pound');
 assert.deepEqual(model.axes.map(a=>a.key),['egg','sugar','fat']);
 assert.deepEqual(model.points[0].coords,[100,100,83]);
 assert.match(model.description,/小麦粉100g固定/);
});

test('automatic mode selects exactly three numeric input fields and reports alternatives',()=>{
 const selected=selectAutoAxes(rows);
 assert.equal(selected.keys.length,3);
 assert.equal(new Set(selected.keys).size,3);
 assert.ok(selected.keys.every(key=>INPUTS.some(field=>field.key===key)));
 assert.ok(selected.score && Number.isFinite(selected.score.score));
 assert.ok(selected.score.accuracy>0);
 assert.ok(selected.alternatives.length>0);
});

test('PCA returns three finite components and projects all input rows',()=>{
 const model=build(rows,anchors,'pca');
 assert.equal(model.axes.length,3);
 assert.equal(model.points.length,rows.length+anchors.length);
 assert.ok(model.points.every(point=>point.coords.length===3&&point.coords.every(Number.isFinite)));
 assert.ok(model.pca.components.every(component=>Number.isFinite(component.variance)));
});

test('all flour not explicitly identified as cake flour is excluded without mutating source rows',()=>{
 const mixed=rows.concat([
  {id:'rice',category:'米粉ケーキ',flour:'米粉',egg:80,sugar:80,fat:30,liquid:50,bp:2},
  {id:'tempura',category:'天ぷら',flour:'天ぷら粉',egg:80,sugar:80,fat:30,liquid:50,bp:2},
  {id:'ambiguous',category:'ケーキ',flour:'小麦粉',egg:80,sugar:80,fat:30,liquid:50,bp:2},
  {id:'bread',category:'ケーキ',flour:'強力粉',egg:80,sugar:80,fat:30,liquid:50,bp:2},
  {id:'blend',category:'ケーキ',flour:'薄力粉・強力粉',egg:80,sugar:80,fat:30,liquid:50,bp:2}
 ]);
 const eligible=require('../semantic-axes.js').eligibleFlourRows(mixed);
 assert.equal(eligible.length,rows.length);
 assert.equal(mixed.length,rows.length+5);
});

test('current deduplicated display rows use source-confirmed flour and registered core-cake assumptions',()=>{
 const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
 const context={};
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../data/svm-field.js'),'utf8'),context);
 const eligible=require('../semantic-axes.js').eligibleFlourRows(context.SVM_FIELD.rows);
 assert.equal(context.SVM_FIELD.rows.length,179);
 assert.equal(context.SVM_FIELD.rows.filter(row=>row.trainingEligible).length,113);
 assert.equal(context.SVM_FIELD.rows.filter(row=>!row.trainingEligible).length,66);
 assert.ok(context.SVM_FIELD.rows.filter(row=>row.trainingEligible).every(row=>row.flour==='薄力粉'||(row.flour==='小麦粉'&&['パウンドケーキ','ジェノワーズ','シフォンケーキ'].includes(row.category))));
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['パウンドケーキ'],22);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['ジェノワーズ'],18);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['シフォンケーキ'],25);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['カステラ'],2);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['エンゼルフード'],5);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['クレープ'],9);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['スコーン'],8);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['ホットケーキ'],3);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['マフィン'],8);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['ワッフル'],4);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['ソーダブレッド'],5);
 assert.equal(context.SVM_FIELD.summary.eligibleCategoryCounts['ポップオーバー'],4);
 assert.equal(context.SVM_FIELD.probabilities.length,14007);
 assert.ok(context.SVM_FIELD.probabilities.every(p=>p.length===context.SVM_FIELD.classes.length));
 assert.ok(context.SVM_FIELD.probabilities.every(p=>Math.abs(p.reduce((sum,v)=>sum+v,0)-1)<0.0001));
 assert.equal(context.SVM_FIELD.summary.trainingTotal,131);
 assert.equal(eligible.length,113);
 assert.equal(selectAutoAxes(eligible).keys.length,3);
 assert.ok(selectAutoAxes(eligible).score && Number.isFinite(selectAutoAxes(eligible).score.score));
});
